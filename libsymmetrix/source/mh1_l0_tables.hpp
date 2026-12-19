#pragma once

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mh1_model_reduction.hpp"

// FP64, model-preparation-owned layer-0 radial factoring tables. The basis is
// ordered [source][receiver][interval][coefficient][NB+1]; column NB is the
// density spline. Q is source-species indexed and receiver independent.
struct Mh1L0Tables {
    int active_type_count = 0;
    int hidden_width = 0;
    int weight_count = 0;
    int basis_width = 0;
    int interval_count = 0;
    double h = 0.0;
    double x0 = 0.0;
    std::vector<int> sorted_active_model_indices;
    std::vector<int> model_index_to_compact;
    std::vector<double> grid;
    std::vector<double> basis;
    std::vector<std::vector<double>> Q;
    std::vector<std::vector<double>> Q_transpose;
    std::vector<int> level_widths;
    double proof_value_residual = 0.0;
    double proof_derivative_residual = 0.0;
    double proof_final_affine_residual = 0.0;
};

struct Mh1L0TablePreparation {
    std::optional<Mh1L0Tables> tables;
    std::string unavailable_reason;
};

// Frozen subset of the loaded model used to fit new active species sets.
struct Mh1L0Source {
    nlohmann::json model;
    Mh1ReducedModel reduced;
    std::string unavailable_reason;
};

Mh1L0Source make_mh1_l0_source(nlohmann::json model, Mh1ReducedModel reduced);
Mh1L0TablePreparation prepare_mh1_l0_tables(
    const nlohmann::json& model,
    const std::vector<int>& sorted_active_model_indices,
    const Mh1ReducedModel* reduced = nullptr);

struct Mh1L0CacheKey {
    std::string model_sha256;
    // Active local rows and their model elements, flattened in sorted local
    // order: [local0, model0, local1, model1, ...].
    std::vector<int> local_to_model;
    std::vector<int> sorted_active_model_indices;
    std::string precision;
    std::string algebra = "m4-l0-v1";

    bool operator==(const Mh1L0CacheKey&) const = default;
};

struct Mh1L0CacheEntry {
    Mh1L0CacheKey key;
    std::shared_ptr<const Mh1L0Tables> tables;
    std::size_t bytes = 0;
    std::size_t in_use = 0;
};

struct Mh1L0CacheDiagnostics {
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::size_t preparations = 0;
    std::size_t entries = 0;
    std::size_t bytes = 0;
    std::size_t evictions = 0;
    std::size_t in_use = 0;
    std::size_t max_entries = 16;
    std::size_t max_bytes = std::size_t{2} * 1024 * 1024 * 1024;
    bool test_cache_only_eviction_observed = false;
    std::size_t test_cache_only_eviction_in_use = 0;
    std::size_t test_cache_only_eviction_entries = 0;
    std::size_t test_cache_only_eviction_delta = 0;
};

// Process-wide, model/mapping/precision-keyed owner for the evaluator-native
// route. An entry with an external shared owner (a prepared evaluator or an
// active call) is pinned; an evicted owner's tables remain valid.
class Mh1L0TableCache {
public:
    std::shared_ptr<Mh1L0CacheEntry> find(const Mh1L0CacheKey& key);
    std::shared_ptr<Mh1L0CacheEntry> insert(
        const Mh1L0CacheKey& key, std::shared_ptr<const Mh1L0Tables> tables);
    void acquire(const std::shared_ptr<Mh1L0CacheEntry>& entry);
    void release(const std::shared_ptr<Mh1L0CacheEntry>& entry);
    void evict();
    void evict_for_testing();
    void configure(
        std::size_t max_entries, std::size_t max_bytes, bool clear = false);
    Mh1L0CacheDiagnostics diagnostics() const;

private:
    void evict_locked();

    mutable std::mutex mutex_;
    std::list<std::shared_ptr<Mh1L0CacheEntry>> entries_;
    std::size_t bytes_ = 0;
    std::size_t max_entries_ = 16;
    std::size_t max_bytes_ = std::size_t{2} * 1024 * 1024 * 1024;
    std::size_t hits_ = 0;
    std::size_t misses_ = 0;
    std::size_t preparations_ = 0;
    std::size_t evictions_ = 0;
    bool test_cache_only_eviction_observed_ = false;
    std::size_t test_cache_only_eviction_in_use_ = 0;
    std::size_t test_cache_only_eviction_entries_ = 0;
    std::size_t test_cache_only_eviction_delta_ = 0;
};

Mh1L0TableCache& mh1_l0_table_cache();
std::size_t mh1_l0_table_bytes(const Mh1L0Tables& tables);
