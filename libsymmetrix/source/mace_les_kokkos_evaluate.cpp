#include "mace_les_kokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

template <typename Precision>
void MACELESKokkos<Precision>::begin_model_evaluation(const int num_nodes)
{
    this->les_.charge_readouts_ready = false;
    this->les_.charge_readout_nodes = 0;
    if (this->model_evaluation_graph_generation == 0)
        throw std::invalid_argument(
            "LES direct evaluation requires the current prepared graph token.");
    if (this->execution_prepared_num_feature_nodes != num_nodes)
        throw std::invalid_argument(
            "LES direct evaluation requires one feature node per atom.");
    if (this->single_layer_tiled_plan_active
        || this->dual_layer_tiled_plan_active)
        throw std::invalid_argument(
            "LES fixed-workspace tiled execution is unavailable.");
    if (!this->les_.geometry_ready
        || this->les_.geometry_active_nodes != num_nodes)
        throw std::invalid_argument(
            "LES evaluation requires fresh LES geometry for the active node count.");
}

template <typename Precision>
void MACELESKokkos<Precision>::prepare_model_readouts(const int num_nodes)
{
    this->prepare_les_charge_readouts(num_nodes);
}

template <typename Precision>
void MACELESKokkos<Precision>::evaluate_model_after_readouts(const int num_nodes)
{
    this->evaluate_les_term(num_nodes);
}

template <typename Precision>
void MACELESKokkos<Precision>::before_model_evaluation_fence()
{
    if (this->use_factorized_async_inference())
        this->enqueue_les_energy_copy();
}

template <typename Precision>
void MACELESKokkos<Precision>::after_model_evaluation_fence()
{
    if (this->use_factorized_async_inference())
        this->publish_les_energy();
}

template <typename Precision>
void MACELESKokkos<Precision>::finish_model_evaluation(const int num_nodes)
{
    if (this->direct_foundation_pipeline_enabled
        && (!les_.results_ready || les_.geometry_active_nodes != num_nodes))
        throw std::logic_error(
            "Staged MACELES evaluation finished without current LES results.");
    this->les_.charge_readouts_ready = false;
    this->les_.charge_readout_nodes = 0;
    this->les_.geometry_ready = false;
    this->les_.results_ready = true;
}

template <typename Precision>
void MACELESKokkos<Precision>::compose_model_forces(const int num_nodes)
{
    this->add_les_explicit_forces(num_nodes);
}

template <typename Precision>
void MACELESKokkos<Precision>::compose_model_stress(const double volume)
{
    this->add_les_explicit_stress(volume);
}

template <typename Precision>
void MACELESKokkos<Precision>::compose_model_segmented_stress(
    const std::span<const double> volumes)
{
    this->add_les_segmented_explicit_stress(volumes);
}

template void MACELESKokkos<float>::begin_model_evaluation(int);
template void MACELESKokkos<double>::begin_model_evaluation(int);
template void MACELESKokkos<float>::prepare_model_readouts(int);
template void MACELESKokkos<double>::prepare_model_readouts(int);
template void MACELESKokkos<float>::evaluate_model_after_readouts(int);
template void MACELESKokkos<double>::evaluate_model_after_readouts(int);
template void MACELESKokkos<float>::before_model_evaluation_fence();
template void MACELESKokkos<double>::before_model_evaluation_fence();
template void MACELESKokkos<float>::after_model_evaluation_fence();
template void MACELESKokkos<double>::after_model_evaluation_fence();
template void MACELESKokkos<float>::finish_model_evaluation(int);
template void MACELESKokkos<double>::finish_model_evaluation(int);
template void MACELESKokkos<float>::compose_model_forces(int);
template void MACELESKokkos<double>::compose_model_forces(int);
template void MACELESKokkos<float>::compose_model_stress(double);
template void MACELESKokkos<double>::compose_model_stress(double);
template void MACELESKokkos<float>::compose_model_segmented_stress(
    std::span<const double>);
template void MACELESKokkos<double>::compose_model_segmented_stress(
    std::span<const double>);

template <typename Precision>
void MACELESKokkos<Precision>::compute_les_charges(const int num_nodes)
{
    if (!les_.parameters)
        throw std::logic_error("LES charge evaluation requires MACELES parameters.");
    if (num_nodes < 0)
        throw std::invalid_argument("LES charge node count cannot be negative.");
    const bool staged = this->direct_foundation_pipeline_enabled;
    if (staged) {
        const std::size_t entries = static_cast<std::size_t>(num_nodes)
            *static_cast<std::size_t>(this->num_channels);
        if (this->foundation_pipeline_m0.extent(0) < entries
            || this->foundation_pipeline_m1.extent(0) < entries
            || this->execution_prepared_node_types.extent(0)
                < static_cast<std::size_t>(num_nodes))
            throw std::invalid_argument(
                "Staged MACE feature extents do not match the LES charge readouts.");
    } else {
        const auto h1 = this->h1_affine_v4()
            ? this->h1_affine_M0_scalar : this->H1;
        if (h1.extent(0) < static_cast<std::size_t>(num_nodes)
            || h1.extent(1) == 0
            || h1.extent_int(2) != this->num_channels
            || this->H2.extent(0) < static_cast<std::size_t>(num_nodes)
            || this->H2.extent_int(1) != this->num_channels)
            throw std::invalid_argument(
                "MACE feature extents do not match the LES charge readouts.");
    }

    const auto old_capacity = les_.latent_charges.extent(0);
    const auto capacity = std::max<std::size_t>(
        old_capacity, static_cast<std::size_t>(num_nodes));
    const bool replace = les_.charge_readout_1.extent(0) < capacity
        || les_.charge_readout_2.extent(0) < capacity
        || les_.charge_readout_2_gradient.extent(0) < capacity
        || les_.charge_readout_2_gradient.extent_int(1) != this->num_channels
        || les_.latent_charges.extent(0) < capacity
        || les_.charge_adjoints.extent(0) < capacity
        || (staged
            && (les_.staged_h2.extent(0) < capacity
                || les_.staged_h2.extent_int(1) != this->num_channels));
    if (replace) {
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            les_.charge_readout_1, capacity);
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            les_.charge_readout_2, capacity);
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            les_.charge_readout_2_gradient, capacity, this->num_channels);
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            les_.latent_charges, capacity);
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            les_.charge_adjoints, capacity);
        if (staged)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.staged_h2, capacity, this->num_channels);
        ++les_.charge_workspace_replacements;
    } else {
        ++les_.charge_workspace_reuses;
    }
    les_.charge_active_nodes = num_nodes;

    const bool async_inference = this->use_factorized_async_inference();
    const auto execution_space = async_inference
        ? this->factorized_execution_space : Kokkos::DefaultExecutionSpace();
    const auto weights = les_.readout_1_weights;
    const auto charge_1 = les_.charge_readout_1;
    const int channels = this->num_channels;
    if (staged) {
        // The staged M0/M1 slabs are row-indexed by the species stable
        // sort; the LES geometry, charges and adjoint seeds stay
        // node-indexed, so every slab access goes through node_to_row.
        const auto m0 = this->foundation_pipeline_m0;
        const auto node_to_row = this->foundation_pipeline_node_to_row;
        Kokkos::parallel_for(
            "Compute staged LES first charge readout",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, num_nodes),
            KOKKOS_LAMBDA (const int node) {
                const int row = node_to_row(node)*channels;
                double value = 0.0;
                for (int channel=0; channel<channels; ++channel)
                    value += weights(channel)*static_cast<double>(
                        m0(row+channel));
                charge_1(node) = value;
            });
    } else {
        const auto h1 = this->h1_affine_v4()
            ? this->h1_affine_M0_scalar : this->H1;
        Kokkos::parallel_for(
            "Compute LES first charge readout",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, num_nodes),
            KOKKOS_LAMBDA (const int node) {
                double value = 0.0;
                for (int channel=0; channel<channels; ++channel)
                    value += weights(channel)
                        *static_cast<double>(h1(node,0,channel));
                charge_1(node) = value;
            });
    }

    Kokkos::View<double**,Kokkos::LayoutRight> h2;
    if (staged) {
        const auto m0 = this->foundation_pipeline_m0;
        const auto m1 = this->foundation_pipeline_m1;
        const auto types = this->execution_prepared_node_types;
        const auto node_to_row = this->foundation_pipeline_node_to_row;
        // Format-4 bases store the H2 skip in the M0 basis and leave the
        // legacy H1 map unallocated; mirror compute_H2's selection so the
        // reconstruction matches the basis the model declares.
        const auto weights_h1 = this->h1_affine_v4()
            ? this->H2_weights_for_M0 : this->H2_weights_for_H1;
        const auto weights_m1 = this->H2_weights_for_M1;
        auto staged_h2 = les_.staged_h2;
        // One work item per output element (the whole-module route's
        // compute_H2 pattern): the per-node serial channel loop starves the
        // device at small node counts, and the per-element input summation
        // order is unchanged.
        Kokkos::parallel_for(
            "Reconstruct staged LES H2",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, std::size_t(0),
                static_cast<std::size_t>(num_nodes)
                    *static_cast<std::size_t>(channels)),
            KOKKOS_LAMBDA (const std::size_t flat) {
                const int node = static_cast<int>(
                    flat/static_cast<std::size_t>(channels));
                const int channel = static_cast<int>(
                    flat%static_cast<std::size_t>(channels));
                const int type = types(node);
                const int row = node_to_row(node)*channels;
                double value = 0.0;
                for (int input=0; input<channels; ++input) {
                    value += static_cast<double>(
                        weights_h1(type,input*channels+channel))
                        *static_cast<double>(m0(row+input));
                    value += static_cast<double>(weights_m1(
                        input*channels+channel))
                        *static_cast<double>(m1(row+input));
                }
                staged_h2(node,channel) = value;
            });
        h2 = Kokkos::subview(
            staged_h2, Kokkos::make_pair(0,num_nodes), Kokkos::ALL);
    } else {
        h2 = Kokkos::subview(
            this->H2, Kokkos::make_pair(0,num_nodes), Kokkos::ALL);
    }
    const auto charge_2 = Kokkos::subview(
        les_.charge_readout_2, Kokkos::make_pair(0,num_nodes));
    const auto charge_2_gradient = Kokkos::subview(
        les_.charge_readout_2_gradient,
        Kokkos::make_pair(0,num_nodes), Kokkos::ALL);
    les_.readout_2.evaluate_gradient(
        execution_space, h2, charge_2, charge_2_gradient, false);

    const auto charges = les_.latent_charges;
    const double output_scale = les_.parameters->output_scale;
    double* const charges_data = charges.data();
    const double* const charge_1_data = charge_1.data();
    const double* const charge_2_data = charge_2.data();
    Kokkos::parallel_for(
        "Sum LES charge readouts",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int node) {
            charges_data[node] = output_scale
                *(charge_1_data[node]+charge_2_data[node]);
        });
    if (!async_inference)
        execution_space.fence("LES charge readout evaluation");
}


template <typename Precision>
void MACELESKokkos<Precision>::prepare_les_charge_readouts(const int num_nodes)
{
    if (!is_mace_les())
        return;
    les_.charge_readouts_ready = false;
    les_.charge_readout_nodes = 0;
    if (!les_.geometry_ready || les_.geometry_active_nodes != num_nodes)
        throw std::invalid_argument(
            "LES evaluation requires fresh LES geometry for the active node count.");

    compute_les_charges(num_nodes);
    les_.charge_readout_nodes = num_nodes;
    les_.charge_readouts_ready = true;
}

template <typename Precision>
void MACELESKokkos<Precision>::evaluate_les_term(const int num_nodes)
{
    if (!is_mace_les())
        return;
    if (!les_.charge_readouts_ready || les_.charge_readout_nodes != num_nodes)
        throw std::logic_error(
            "LES charge readout state is unavailable or does not match the active node count.");

    les_.charge_readouts_ready = false;
    les_.charge_readout_nodes = 0;
    les_.evaluation_execution_space_selected = true;
    les_.evaluation_execution_space_factorized =
        uses_prepared_execution(this->streamed_edges);
    const auto execution_space = les_.evaluation_execution_space_factorized
        ? this->factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (les_.segmented_geometry_active) {
        const std::size_t graph_count = les_.segment_cells.size();
        const std::size_t nodes_size = static_cast<std::size_t>(num_nodes);
        if (les_.segmented_atomic_energies.extent(0) < nodes_size)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.segmented_atomic_energies, nodes_size);
        if (les_.segmented_explicit_forces.extent(0) < 3*nodes_size)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.segmented_explicit_forces, 3*nodes_size);
        if (les_.segmented_charge_adjoints.extent(0) < nodes_size)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.segmented_charge_adjoints, nodes_size);
        if (les_.segmented_strain_derivatives.extent(0) < 9*graph_count)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.segmented_strain_derivatives, 9*graph_count);
        if (les_.segmented_energies_device.extent(0) < graph_count)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                les_.segmented_energies_device, graph_count);
        if (les_.energy_device.data() == nullptr)
            les_.energy_device = Kokkos::View<double>("LES segmented energy");
        les_.segmented_energies.assign(graph_count, 0.0);

        auto seg_energies_dev = les_.segmented_energies_device;
        auto seg_strain_dev = les_.segmented_strain_derivatives;
        const bool particle_mesh = les_.periodic_algorithm
            == symmetrix::les::LESPeriodicAlgorithm::particle_mesh;
        for (std::size_t graph=0; graph<graph_count; ++graph) {
            const std::size_t begin = static_cast<std::size_t>(
                les_.segment_atom_offsets[graph]);
            const std::size_t end = static_cast<std::size_t>(
                les_.segment_atom_offsets[graph+1]);
            const std::size_t count = end-begin;
            if (count == 0) {
                Kokkos::parallel_for(
                    "Zero empty LES segment outputs",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                        execution_space, 0, 9),
                    KOKKOS_LAMBDA (const int c) {
                        seg_strain_dev(9*graph+c) = 0.0;
                        if (c == 0)
                            seg_energies_dev(graph) = 0.0;
                    });
                continue;
            }
            const auto seg_charges = Kokkos::subview(
                les_.latent_charges, Kokkos::make_pair(begin, end));
            const auto seg_positions = Kokkos::subview(
                les_.positions, Kokkos::make_pair(3*begin, 3*end));
            symmetrix::les::MonopoleDeviceResult result;
            if (les_.segment_periodic[graph]) {
                const std::vector<double> cell_values(
                    les_.segment_cells[graph].begin(),
                    les_.segment_cells[graph].end());
                if (particle_mesh) {
                    les_.monopole->prepare_particle_count_change(
                        execution_space, count);
                    les_.monopole->prepare_periodic_geometry(
                        execution_space,
                        cell_values,
                        std::span<const double>(
                            les_.segmented_positions_host.data()+3*begin,
                            3*count),
                        seg_positions,
                        count);
                } else {
                    les_.monopole->prepare_periodic(execution_space, cell_values);
                }
                result = les_.monopole->compute_periodic_device(
                    execution_space, seg_charges, seg_positions, count);
            } else {
                if (particle_mesh)
                    les_.monopole->prepare_particle_count_change(
                        execution_space, count);
                result = les_.monopole->compute_nonperiodic_device(
                    execution_space, seg_charges, seg_positions, count);
            }
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    les_.segmented_atomic_energies, Kokkos::make_pair(begin, end)),
                Kokkos::subview(
                    result.atomic_energies, Kokkos::make_pair(std::size_t(0), count)));
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    les_.segmented_explicit_forces,
                    Kokkos::make_pair(3*begin, 3*end)),
                Kokkos::subview(
                    result.forces, Kokkos::make_pair(std::size_t(0), 3*count)));
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    les_.segmented_charge_adjoints, Kokkos::make_pair(begin, end)),
                Kokkos::subview(
                    result.charge_adjoints, Kokkos::make_pair(std::size_t(0), count)));
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    les_.segmented_strain_derivatives,
                    Kokkos::make_pair(9*graph, 9*(graph+1))),
                Kokkos::subview(
                    result.strain_derivative,
                    Kokkos::make_pair(std::size_t(0), std::size_t(9))));
            const auto seg_e_src = result.energy;
            Kokkos::parallel_for(
                "Record LES segment energy",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                    execution_space, 0, 1),
                KOKKOS_LAMBDA (const int) {
                    seg_energies_dev(graph) = seg_e_src();
                });
        }
        auto total_e_dev = les_.energy_device;
        Kokkos::parallel_reduce(
            "Sum segmented LES energy",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(execution_space, 0, graph_count),
            KOKKOS_LAMBDA (const std::size_t graph, double& sum) {
                sum += seg_energies_dev(graph);
            },
            total_e_dev);
        les_.atomic_energies = les_.segmented_atomic_energies;
        les_.explicit_forces = les_.segmented_explicit_forces;
        les_.charge_adjoints = les_.segmented_charge_adjoints;
        les_.strain_derivative = Kokkos::subview(
            les_.segmented_strain_derivatives,
            Kokkos::make_pair(std::size_t(0), std::size_t(9)));
        auto host_seg = Kokkos::View<
            double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                les_.segmented_energies.data(), graph_count);
        Kokkos::deep_copy(
            execution_space,
            host_seg,
            Kokkos::subview(
                les_.segmented_energies_device,
                Kokkos::make_pair(std::size_t(0), graph_count)));
        if (!this->use_factorized_async_inference())
            publish_les_energy();
    } else {
        const auto result = les_.periodic
            ? les_.monopole->compute_periodic_device(
                execution_space, les_.latent_charges, les_.positions,
                static_cast<std::size_t>(num_nodes))
            : les_.monopole->compute_nonperiodic_device(
                execution_space, les_.latent_charges, les_.positions,
                static_cast<std::size_t>(num_nodes));
        les_.atomic_energies = result.atomic_energies;
        les_.energy_device = result.energy;
        les_.explicit_forces = result.forces;
        les_.charge_adjoints = result.charge_adjoints;
        les_.strain_derivative = result.strain_derivative;
        if (!this->use_factorized_async_inference())
            publish_les_energy();
    }

    const auto energies = this->node_energies;
    const auto les_energies = les_.atomic_energies;
    Kokkos::parallel_for(
        "Compose LES atomic energies",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int node) {
            energies(node) += les_energies(node);
        });
    if (les_.charge_adjoint_accumulation_enabled)
        accumulate_les_charge_readout_adjoints(num_nodes);
    if (!this->use_factorized_async_inference())
        execution_space.fence("Compose LES energy and charge adjoints");
    les_.results_ready = true;
}

template <typename Precision>
void MACELESKokkos<Precision>::enqueue_les_energy_copy()
{
    if (les_.energy_device.data() == nullptr)
        throw std::logic_error("LES device energy is unavailable.");
    Kokkos::deep_copy(
        this->factorized_execution_space, les_.energy_host, les_.energy_device);
    les_.energy_copy_pending = true;
}

template <typename Precision>
void MACELESKokkos<Precision>::publish_les_energy()
{
    if (les_.energy_device.data() == nullptr)
        throw std::logic_error("LES device energy is unavailable.");
    if (!les_.energy_copy_pending)
        Kokkos::deep_copy(les_.energy_host, les_.energy_device);
    les_.energy = les_.energy_host();
    les_.energy_copy_pending = false;
}

template <typename Precision>
void MACELESKokkos<Precision>::add_les_explicit_forces(const int num_nodes)
{
    if (!is_mace_les())
        return;
    if (!les_.results_ready
        || les_.explicit_forces.extent(0) < 3*static_cast<std::size_t>(num_nodes))
        throw std::logic_error("LES explicit forces are not ready.");
    const auto forces = this->atom_forces;
    const auto les_forces = les_.explicit_forces;
    Kokkos::parallel_for(
        "Compose LES explicit atom forces",
        Kokkos::RangePolicy<decltype(this->factorized_execution_space),
            Kokkos::IndexType<std::size_t>>(
            this->factorized_execution_space, 0, 3*static_cast<std::size_t>(num_nodes)),
        KOKKOS_LAMBDA (const std::size_t index) {
            forces(index) += les_forces(index);
        });
}

template <typename Precision>
void MACELESKokkos<Precision>::add_les_explicit_stress(const double volume)
{
    if (!is_mace_les())
        return;
    if (!les_.results_ready || les_.strain_derivative.extent(0) != 9)
        throw std::logic_error("LES explicit stress is not ready.");
    const auto stress = this->stress_tensor;
    const auto derivative = les_.strain_derivative;
    Kokkos::parallel_for(
        "Compose LES explicit stress",
        Kokkos::RangePolicy<decltype(this->factorized_execution_space)>(
            this->factorized_execution_space, 0, 9),
        KOKKOS_LAMBDA (const int component) {
            stress(component) += derivative(component)/volume;
        });
}

template <typename Precision>
void MACELESKokkos<Precision>::add_les_segmented_explicit_stress(
    const std::span<const double> volumes)
{
    if (!is_mace_les() || !les_.segmented_geometry_active)
        return;
    const std::size_t graph_count = volumes.size();
    if (!les_.results_ready
        || les_.segmented_strain_derivatives.extent(0) < 9*graph_count
        || this->stress_tensor.extent(0) < 9*graph_count)
        throw std::logic_error("LES segmented explicit stress is not ready.");
    const auto stress = this->stress_tensor;
    const auto derivatives = les_.segmented_strain_derivatives;
    const auto device_volumes = this->execution_prepared_batch_volumes;
    Kokkos::parallel_for(
        "Compose LES segmented explicit stress",
        Kokkos::RangePolicy<decltype(this->factorized_execution_space),
            Kokkos::IndexType<std::size_t>>(
            this->factorized_execution_space, 0, 9*graph_count),
        KOKKOS_LAMBDA (const std::size_t flat) {
            const std::size_t graph = flat/9;
            stress(flat) += derivatives(flat)/device_volumes(graph);
        });
}

template <typename Precision>
void MACELESKokkos<Precision>::accumulate_les_charge_readout_adjoints(
    const int num_nodes)
{
    if (!les_.parameters)
        throw std::logic_error("LES charge reverse requires MACELES parameters.");
    if (num_nodes < 0 || num_nodes != les_.charge_active_nodes)
        throw std::invalid_argument(
            "LES charge reverse node count does not match the saved readout.");
    const bool staged = this->direct_foundation_pipeline_enabled;
    if (les_.charge_adjoints.extent(0) < static_cast<std::size_t>(num_nodes)
        || les_.charge_readout_2_gradient.extent(0)
            < static_cast<std::size_t>(num_nodes)
        || les_.charge_readout_2_gradient.extent_int(1) != this->num_channels)
        throw std::invalid_argument(
            "LES charge reverse extents do not match the MACE adjoint buffers.");
    const std::size_t feature_entries = static_cast<std::size_t>(num_nodes)
        *static_cast<std::size_t>(this->num_channels);
    if (staged) {
        if (this->foundation_pipeline_m0_scalar_adj.extent(0) < feature_entries
            || this->foundation_pipeline_m1_adj.extent(0) < feature_entries
            || this->execution_prepared_node_types.extent(0)
                < static_cast<std::size_t>(num_nodes))
            throw std::invalid_argument(
                "Staged MACE adjoint extents do not match the LES charge readouts.");
    } else if (this->H1_adj.extent(0) < static_cast<std::size_t>(num_nodes)
        || this->H1_adj.extent(1) == 0
        || this->H1_adj.extent_int(2) != this->num_channels
        || this->H2_adj.extent(0) < static_cast<std::size_t>(num_nodes)
        || this->H2_adj.extent_int(1) != this->num_channels) {
        throw std::invalid_argument(
            "LES charge reverse extents do not match the MACE adjoint buffers.");
    }

    const auto execution_space = this->use_factorized_async_inference()
        ? this->factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (staged) {
        auto m0_adj = this->foundation_pipeline_m0_scalar_adj;
        auto m1_adj = this->foundation_pipeline_m1_adj;
        // Same basis selection as the forward reconstruction; format-4
        // adjoints must seed the M0 map, not the unallocated legacy H1 map.
        const auto weights_h1 = this->h1_affine_v4()
            ? this->H2_weights_for_M0 : this->H2_weights_for_H1;
        const auto charge_adjoint = les_.charge_adjoints;
        const auto readout_2_gradient = les_.charge_readout_2_gradient;
        const auto readout_1 = les_.readout_1_weights;
        const auto weights_m1 = this->H2_weights_for_M1;
        const auto types = this->execution_prepared_node_types;
        const auto node_to_row = this->foundation_pipeline_node_to_row;
        const int channels = this->num_channels;
        const double output_scale = les_.parameters->output_scale;
        // One work item per output element, accumulating the per-element
        // term sequence in registers before a single store: the addition
        // order and per-term Precision casts match the read-modify-write
        // form exactly, and the per-node serial channel loop starves the
        // device at small node counts.
        Kokkos::parallel_for(
            "Accumulate LES adjoints into staged m0/m1",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, std::size_t(0),
                static_cast<std::size_t>(num_nodes)
                    *static_cast<std::size_t>(channels)),
            KOKKOS_LAMBDA (const std::size_t flat) {
                const int node = static_cast<int>(
                    flat/static_cast<std::size_t>(channels));
                const int channel = static_cast<int>(
                    flat%static_cast<std::size_t>(channels));
                const int type = types(node);
                const double seed = output_scale*charge_adjoint(node);
                const int index = node_to_row(node)*channels+channel;
                Precision m0_value = m0_adj(index);
                Precision m1_value = m1_adj(index);
                m0_value += static_cast<Precision>(
                    seed*static_cast<double>(readout_1(channel)));
                for (int input=0; input<channels; ++input) {
                    const double h2_seed = seed
                        *readout_2_gradient(node,input);
                    m0_value += static_cast<Precision>(
                        h2_seed*static_cast<double>(
                            weights_h1(type,channel*channels+input)));
                    m1_value += static_cast<Precision>(
                        h2_seed*static_cast<double>(
                            weights_m1(channel*channels+input)));
                }
                m0_adj(index) = m0_value;
                m1_adj(index) = m1_value;
            });
        if (!this->use_factorized_async_inference())
            execution_space.fence("Staged LES charge readout reverse");
        return;
    }
    const auto h2_adjoint = this->H2_adj;
    const auto charge_adjoint = les_.charge_adjoints;
    const auto readout_1_weights = les_.readout_1_weights;
    const auto readout_2_gradient = les_.charge_readout_2_gradient;
    const double output_scale = les_.parameters->output_scale;
    const int channels = this->num_channels;
    const std::size_t entries = static_cast<std::size_t>(num_nodes)
        *static_cast<std::size_t>(channels);
    if (this->h1_affine_v4()) {
        this->ensure_h1_affine_capacity(num_nodes);
        const auto direct = this->h1_affine_M0_direct_adj;
        Kokkos::parallel_for(
            "Accumulate LES affine charge readout adjoints",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, std::size_t(0), entries),
            KOKKOS_LAMBDA (const std::size_t index) {
                const int node = static_cast<int>(
                    index/static_cast<std::size_t>(channels));
                const int channel = static_cast<int>(
                    index%static_cast<std::size_t>(channels));
                const double seed = output_scale*charge_adjoint(node);
                direct(node,channel) += seed*readout_1_weights(channel);
                h2_adjoint(node,channel) +=
                    seed*readout_2_gradient(node,channel);
            });
    } else {
        const auto h1_adjoint = this->H1_adj;
        Kokkos::parallel_for(
            "Accumulate LES charge readout adjoints",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, std::size_t(0), entries),
            KOKKOS_LAMBDA (const std::size_t index) {
                const int node = static_cast<int>(
                    index/static_cast<std::size_t>(channels));
                const int channel = static_cast<int>(
                    index%static_cast<std::size_t>(channels));
                const double seed = output_scale*charge_adjoint(node);
                h1_adjoint(node,0,channel) += static_cast<Precision>(
                    seed*readout_1_weights(channel));
                h2_adjoint(node,channel) +=
                    seed*readout_2_gradient(node,channel);
            });
    }
    if (!this->use_factorized_async_inference())
        execution_space.fence("LES charge readout reverse");
}

template <typename Precision>
std::size_t MACELESKokkos<Precision>::les_charge_workspace_active_bytes() const
{
    const std::size_t active_nodes =
        static_cast<std::size_t>(les_.charge_active_nodes);
    const std::size_t slab_nodes = this->tile_v4_workspace_owned
        ? std::min<std::size_t>(active_nodes, les_.staged_h2.extent(0))
        : active_nodes;
    const std::size_t channels = static_cast<std::size_t>(this->num_channels);
    return sizeof(double) * active_nodes * 4u
        + sizeof(double) * slab_nodes * channels
        + (this->direct_foundation_pipeline_enabled
            ? sizeof(double) * slab_nodes * channels
            : 0)
        + les_.readout_2.estimated_workspace_bytes(slab_nodes, true);
}

template <typename Precision>
std::size_t MACELESKokkos<Precision>::les_charge_workspace_capacity_bytes() const
{
    return sizeof(double)*(les_.charge_readout_1.size()
        +les_.charge_readout_2.size()+les_.charge_readout_2_gradient.size()
        +les_.latent_charges.size()+les_.charge_adjoints.size()
        +les_.staged_h2.size())
        +les_.readout_2.workspace_bytes();
}


template void MACELESKokkos<float>::compute_les_charges(int);
template void MACELESKokkos<double>::compute_les_charges(int);
template void MACELESKokkos<float>::prepare_les_charge_readouts(int);
template void MACELESKokkos<double>::prepare_les_charge_readouts(int);
template void MACELESKokkos<float>::evaluate_les_term(int);
template void MACELESKokkos<double>::evaluate_les_term(int);
template void MACELESKokkos<float>::enqueue_les_energy_copy();
template void MACELESKokkos<double>::enqueue_les_energy_copy();
template void MACELESKokkos<float>::publish_les_energy();
template void MACELESKokkos<double>::publish_les_energy();
template void MACELESKokkos<float>::add_les_explicit_forces(int);
template void MACELESKokkos<double>::add_les_explicit_forces(int);
template void MACELESKokkos<float>::add_les_explicit_stress(double);
template void MACELESKokkos<double>::add_les_explicit_stress(double);
template void MACELESKokkos<float>::add_les_segmented_explicit_stress(
    std::span<const double>);
template void MACELESKokkos<double>::add_les_segmented_explicit_stress(
    std::span<const double>);
template void MACELESKokkos<float>::accumulate_les_charge_readout_adjoints(int);
template void MACELESKokkos<double>::accumulate_les_charge_readout_adjoints(int);
template std::size_t MACELESKokkos<float>::les_charge_workspace_active_bytes() const;
template std::size_t MACELESKokkos<double>::les_charge_workspace_active_bytes() const;
template std::size_t MACELESKokkos<float>::les_charge_workspace_capacity_bytes() const;
template std::size_t MACELESKokkos<double>::les_charge_workspace_capacity_bytes() const;
