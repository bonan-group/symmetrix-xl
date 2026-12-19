#pragma once

#include <array>
#include <memory>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "multilayer_perceptron.hpp"
#include "radial_table_cache.hpp"

struct RadialSplineData {
    std::vector<std::vector<double>> values;
    std::vector<std::vector<double>> derivatives;
};

enum class CompactRadialProjectionLayout {
    row_major_output_by_embedding,
};

struct FactorizedRadialData {
    RadialSplineData penultimate;
    std::vector<double> final_projection;
    int embedding_width = 0;
    int output_width = 0;
    CompactRadialProjectionLayout projection_layout =
        CompactRadialProjectionLayout::row_major_output_by_embedding;

    void validate() const;
    RadialSplineData reconstruct_projected() const;
};

struct CompactRadialFactorizedPairTables {
    FactorizedRadialData R0;
    FactorizedRadialData R1;
};

struct CompactRadialFactorizationReport {
    int embedding_width;
    int output_width;
    double max_value_error;
    double max_derivative_error;
};

struct CompactRadialNetworkGradients {
    std::vector<std::vector<double>> weights;
};

// One compact network's forward state at every spline node of one species
// pair: model constants, so a reverse can read them instead of repeating the
// forward pass for every node. ``values[layer]`` holds ``points*shape[layer]``
// node-major entries; ``preactivations[layer]`` holds the layer's affine input
// in the same layout.
struct CompactRadialNetworkActivations {
    bool factorized = false;
    std::vector<std::vector<double>> values;
    std::vector<std::vector<double>> preactivations;
};

struct CompactRadialPairTables {
    RadialSplineData R0;
    RadialSplineData R1;
    RadialSplineData A0;
    RadialSplineData A1;
};

class CompactRadialModel {
public:
    struct Network {
        std::vector<int> shape;
        std::vector<std::vector<double>> weights;
        double activation_scale;
        bool tanh_square;
        std::unique_ptr<MultilayerPerceptron> mlp;
    };

    CompactRadialModel(
        std::string definition_json,
        std::vector<int> atomic_numbers,
        double r_cut);

    CompactRadialPairTables materialize_pair(int type_i, int type_j);
    CompactRadialPairTables materialize_projected_pair(int type_i, int type_j);
    FactorizedRadialData materialize_factorized_r0(int type_i, int type_j);
    CompactRadialFactorizedPairTables materialize_factorized_pair(
        int type_i,
        int type_j);
    std::shared_ptr<const CompactRadialPairTables> cached_projected_pair(
        int type_i, int type_j);
    std::shared_ptr<const FactorizedRadialData> cached_factorized_r0(
        int type_i, int type_j);
    std::shared_ptr<const CompactRadialFactorizedPairTables> cached_factorized_pair(
        int type_i, int type_j);
    void set_cache_limits(std::size_t max_bytes, std::size_t max_entries)
    {
        pair_cache.set_limits(max_bytes, max_entries);
    }
    nlohmann::json cache_report() const { return pair_cache.report(); }
    CompactRadialFactorizationReport factorization_report(
        const std::string& network_name,
        int type_i,
        int type_j);
    std::vector<double> transpose_spline_coefficients(
        const std::string& network_name,
        const std::vector<double>& coefficient_adjoints,
        int pair_count,
        int function_count);
    CompactRadialNetworkGradients backpropagate_network_nodal_values(
        const std::string& network_name,
        const std::vector<std::pair<int,int>>& pair_types,
        const std::vector<double>& nodal_value_adjoints,
        bool factorized,
        const std::vector<double>& final_projection_adjoints = {});
    CompactRadialNetworkActivations materialize_network_activations(
        const std::string& network_name,
        int type_i,
        int type_j,
        bool factorized);
    CompactRadialNetworkGradients backpropagate_network_nodal_values(
        const std::string& network_name,
        const std::vector<std::pair<int,int>>& pair_types,
        const std::vector<double>& nodal_value_adjoints,
        const std::vector<const CompactRadialNetworkActivations*>& activations,
        bool factorized,
        const std::vector<double>& final_projection_adjoints = {});
    std::vector<std::pair<int,int>> network_weight_shapes(
        const std::string& network_name);

    double spline_h() const;
    double spline_h(const std::string& network_name) const;
    double spline_min() const;
    int num_spline_points() const;
    int num_spline_points(const std::string& network_name) const;
    bool has_A0() const;
    bool has_A1() const;
    bool has_R1() const;
    bool uses_distance_transform() const { return use_agnesi; }

    // Shared nodal derivative system used by compact radial tables.
    static std::vector<double> spline_derivatives(
        const std::vector<double>& values, double h);

private:
    double grid_min;
    int spline_points;
    double cutoff_r_max;
    int cutoff_p;
    double h;
    int r0_spline_points;
    double r0_h;
    int r1_spline_points;
    double r1_h;
    std::vector<int> atomic_numbers;
    std::vector<double> bessel_weights;
    double bessel_prefactor;

    bool use_agnesi;
    double agnesi_a;
    double agnesi_q;
    double agnesi_p;
    std::vector<double> covalent_radii;

    Network R0_network;
    std::unique_ptr<Network> R1_network;
    std::unique_ptr<Network> A0_network;
    std::unique_ptr<Network> A1_network;
    std::array<std::vector<double>,2> spline_derivative_operators;

    enum class PairTableKind { projected, factorized_r0, factorized_both };
    using PairTableKey = std::tuple<int, int, PairTableKind>;
    using PairTable = std::variant<CompactRadialPairTables, FactorizedRadialData,
        CompactRadialFactorizedPairTables>;
    RadialTableCache<PairTableKey, PairTable> pair_cache{256u*1024u*1024u, 1024};

    template <typename Table, typename Build>
    std::shared_ptr<const Table> cached_pair(
        int type_i, int type_j, PairTableKind kind, Build build);

    static int interaction_index(const std::string& network_name);
    int network_spline_points(const std::string& network_name) const;
    double network_spline_h(const std::string& network_name) const;
    std::vector<double> radial_features(
        int type_i, int type_j, int points, double spacing) const;
    RadialSplineData evaluate_network(
        Network& network,
        const std::vector<double>& features,
        int points,
        double spacing);
    FactorizedRadialData evaluate_factorized_network(
        Network& network,
        const std::vector<double>& features,
        int points,
        double spacing);
    Network& radial_network(const std::string& name);
    const std::vector<double>& spline_derivative_operator(int interaction);
};
