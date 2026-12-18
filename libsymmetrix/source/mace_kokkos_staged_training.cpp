#include "mace_kokkos.hpp"

#include <KokkosBlas3_gemm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

template <typename Precision>
struct MACEKokkos<Precision>::StagedTrainingWorkspace {
    struct StageTree {
        int input_components = 0;
        int output_components = 0;
        int value_count = 0;
        int num_products = 0;
        int num_basis = 0;
        Kokkos::View<int*> prod_dst;
        Kokkos::View<int*> prod_left;
        Kokkos::View<int*> prod_right;
        Kokkos::View<double*> prod_coeff;
        Kokkos::View<Precision*> prod_coeff_p;
        Kokkos::View<int*> basis_out;
        Kokkos::View<int*> basis_start;
        Kokkos::View<int*> basis_width;
    };

    bool initialized = false;
    int channels = 0;
    int num_elements = 0;
    int readout_hidden = 0;
    int orders = 0;
    int degrees = 0;
    bool composite = false;
    double readout_scale = 1.0;

    std::size_t off_linear = 0;
    std::size_t off_first = 0;
    std::size_t off_last = 0;
    std::size_t readout_param_count = 0;
    std::size_t off_skip = 0;
    std::size_t off_h2_m1 = 0;
    std::size_t off_m0 = 0;
    std::size_t off_m1 = 0;
    std::size_t off_h1 = 0;
    std::vector<std::size_t> off_a1;
    std::vector<std::size_t> a1_widths;
    std::size_t full_param_count = 0;
    std::size_t max_gemm_elems = 0;

    StageTree m0_tree;
    StageTree m1_tree;

    Kokkos::View<double*> d_params;
    Kokkos::View<double*> d_grad_accum;
    Kokkos::View<Precision*> d_params_p;
    Kokkos::View<double*> d_eff_skip;
    Kokkos::View<double*> d_eff_linear;
    Kokkos::View<double*> d_readout_m1_tmp;
    Kokkos::View<double*> d_readout_hidden_tmp;

    // On-device optimizer state buffers (lazily allocated per active optimizer).
    Kokkos::View<double*> d_first_moment;
    Kokkos::View<double*> d_second_moment;
    Kokkos::View<double*> d_max_second_moment;
    Kokkos::View<double*> d_momentum;

    std::uint64_t cached_graph_gen = 0;
    std::vector<std::int64_t> cached_atom_offsets;
    Kokkos::View<int*> d_node_to_struct;
    std::uint64_t cached_m_tasks_gen = 0;
    std::vector<int> cached_group_offsets;
    std::vector<int> cached_group_types;
    int cached_m_task_count = 0;
    Kokkos::View<int*> d_m_tasks;
    Kokkos::View<int*, Kokkos::HostSpace> h_group_beg;
    Kokkos::View<int*, Kokkos::HostSpace> h_group_end;
    Kokkos::View<int*, Kokkos::HostSpace> h_group_sp;

    std::size_t cap_nodes = 0;
    std::size_t cap_structs = 0;
    Kokkos::View<double*> d_struct_seeds;
    Kokkos::View<double*> d_row_seeds;
    Kokkos::View<Precision*> d_x;
    Kokkos::View<Precision*> d_hidden;
    Kokkos::View<Precision*> d_pre;
    Kokkos::View<Precision*> d_deriv;
    Kokkos::View<Precision*> d_dh;
    Kokkos::View<Precision*> d_dx;
    Kokkos::View<Precision*> d_scaled_adj;
    Kokkos::View<Precision*> d_gemm_tmp;
    Kokkos::View<double*> d_m_fallback;
};

template <typename Precision>
void MACEKokkos<Precision>::StagedTrainingDeleter::operator()(
    StagedTrainingWorkspace* ptr) const noexcept
{
    delete ptr;
}

namespace {

using ExecSpace = Kokkos::DefaultExecutionSpace;
constexpr bool kHostExecSpace = std::is_same_v<
    typename ExecSpace::memory_space, Kokkos::HostSpace>;

template <typename T>
void upload_host_vector(
    const ExecSpace& exec,
    Kokkos::View<T*>& dst,
    const char* label,
    const std::vector<T>& src)
{
    if (dst.extent(0) != src.size())
        dst = Kokkos::View<T*>(
            Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), src.size());
    if (src.empty())
        return;
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        host(src.data(), src.size());
    Kokkos::deep_copy(exec, dst, host);
}

template <typename Precision>
void parse_stage_tree(
    const ExecSpace& exec,
    const nlohmann::json& stage,
    typename MACEKokkos<Precision>::StagedTrainingWorkspace::StageTree& tree,
    const char* label)
{
    tree.input_components = stage.at("input_components").get<int>();
    tree.output_components = stage.at("output_components").get<int>();
    tree.value_count = stage.at("value_count").get<int>();
    const auto& products = stage.at("products");
    const auto& coefficients = stage.at("coefficients");
    const auto& basis = stage.at("basis");
    tree.num_products = static_cast<int>(products.size());
    tree.num_basis = static_cast<int>(basis.size());

    std::vector<int> prod_dst(tree.num_products);
    std::vector<int> prod_left(tree.num_products);
    std::vector<int> prod_right(tree.num_products);
    std::vector<double> prod_coeff(tree.num_products);
    std::vector<Precision> prod_coeff_p(tree.num_products);
    for (int i = 0; i < tree.num_products; ++i) {
        prod_dst[i] = products[i][0].get<int>();
        prod_left[i] = products[i][1].get<int>();
        prod_right[i] = products[i][2].get<int>();
        const double c = coefficients[i].get<double>();
        prod_coeff[i] = c;
        prod_coeff_p[i] = static_cast<Precision>(c);
    }
    std::vector<int> basis_out(tree.num_basis);
    std::vector<int> basis_start(tree.num_basis);
    std::vector<int> basis_width(tree.num_basis);
    for (int i = 0; i < tree.num_basis; ++i) {
        basis_out[i] = basis[i][0].get<int>();
        basis_start[i] = basis[i][1].get<int>();
        basis_width[i] = basis[i][2].get<int>();
    }

    upload_host_vector(exec, tree.prod_dst, label, prod_dst);
    upload_host_vector(exec, tree.prod_left, label, prod_left);
    upload_host_vector(exec, tree.prod_right, label, prod_right);
    upload_host_vector(exec, tree.prod_coeff, label, prod_coeff);
    upload_host_vector(exec, tree.prod_coeff_p, label, prod_coeff_p);
    upload_host_vector(exec, tree.basis_out, label, basis_out);
    upload_host_vector(exec, tree.basis_start, label, basis_start);
    upload_host_vector(exec, tree.basis_width, label, basis_width);
}

template <typename Precision>
void cast_double_to_precision(
    const ExecSpace& exec,
    const Kokkos::View<const double*>& src,
    std::size_t src_offset,
    const Kokkos::View<Precision*>& dst,
    std::size_t dst_offset,
    std::size_t count)
{
    Kokkos::parallel_for(
        "staged_training_cast_d2p",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, count),
        KOKKOS_LAMBDA(const std::size_t i) {
            dst(dst_offset + i) = static_cast<Precision>(src(src_offset + i));
        });
}

template <typename Precision>
void sync_readout_tables_kernel(
    const ExecSpace& exec,
    int S, int H, int C, bool composite,
    const Kokkos::View<const double*>& d_params,
    std::size_t off_linear, std::size_t off_first, std::size_t off_last,
    std::size_t off_skip, std::size_t off_h2_m1, std::size_t off_h1,
    const Kokkos::View<double*>& d_eff_linear,
    const Kokkos::View<double*>& d_eff_skip,
    const Kokkos::View<double*>& d_readout_m1_tmp,
    const Kokkos::View<double*>& d_readout_hidden_tmp,
    const Kokkos::View<Precision*>& readout_m0,
    const Kokkos::View<Precision*>& readout_hidden_m0,
    const Kokkos::View<Precision*>& readout_m1,
    const Kokkos::View<double*>& readout_last)
{
    using DMat = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;
    using CDMat = Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;

    // Copy readout_last (H doubles).
    Kokkos::parallel_for(
        "staged_training_sync_last",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, H),
        KOKKOS_LAMBDA(const int h) {
            readout_last(h) = d_params(off_last + static_cast<std::size_t>(h));
        });

    if (!composite) {
        // eff_linear = H1[0] @ linear  (C x C) @ (C,) -> (C,)
        Kokkos::parallel_for(
            "staged_training_sync_eff_linear",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, C),
            KOKKOS_LAMBDA(const int i) {
                double sum = 0.0;
                const std::size_t row_off = off_h1
                    + static_cast<std::size_t>(i) * static_cast<std::size_t>(C);
                for (int k = 0; k < C; ++k) {
                    sum += d_params(row_off + static_cast<std::size_t>(k))
                        * d_params(off_linear + static_cast<std::size_t>(k));
                }
                d_eff_linear(i) = sum;
            });

        // eff_skip[s] = H1[0] @ skip[s] via KokkosBlas::gemm
        CDMat h1_0(d_params.data() + off_h1, C, C);
        for (int s = 0; s < S; ++s) {
            const std::size_t s_off = static_cast<std::size_t>(s)
                * static_cast<std::size_t>(C) * static_cast<std::size_t>(C);
            CDMat skip_s(d_params.data() + off_skip + s_off, C, C);
            DMat eff_s(d_eff_skip.data() + s_off, C, C);
            KokkosBlas::gemm(exec, "N", "N", 1.0, h1_0, skip_s, 0.0, eff_s);
        }
    }

    // Tile linear into readout_m0 (S * C).
    Kokkos::parallel_for(
        "staged_training_sync_readout_m0",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, S * C),
        KOKKOS_LAMBDA(const int idx) {
            const int c = idx % C;
            const double val = composite
                ? d_params(off_linear + static_cast<std::size_t>(c))
                : d_eff_linear(c);
            readout_m0(idx) = static_cast<Precision>(val);
        });

    // readout_m1 = first @ H2_M1.T  ((H, C) @ (C, C) -> (H, C)) via KokkosBlas::gemm
    CDMat first_mat(d_params.data() + off_first, H, C);
    CDMat h2_m1_mat(d_params.data() + off_h2_m1, C, C);
    if constexpr (std::is_same_v<Precision, double>) {
        DMat out_m1(readout_m1.data(), H, C);
        KokkosBlas::gemm(exec, "N", "T", 1.0, first_mat, h2_m1_mat, 0.0, out_m1);
    } else {
        DMat tmp_m1(d_readout_m1_tmp.data(), H, C);
        KokkosBlas::gemm(exec, "N", "T", 1.0, first_mat, h2_m1_mat, 0.0, tmp_m1);
        cast_double_to_precision<Precision>(
            exec, d_readout_m1_tmp, 0, readout_m1, 0,
            static_cast<std::size_t>(H) * C);
    }

    // readout_hidden_m0[s] = first @ skip_eff[s].T  ((H, C) @ (C, C) -> (H, C))
    for (int s = 0; s < S; ++s) {
        const std::size_t s_cc = static_cast<std::size_t>(s)
            * static_cast<std::size_t>(C) * C;
        const std::size_t s_hc = static_cast<std::size_t>(s)
            * static_cast<std::size_t>(H) * C;
        const double* skip_ptr = composite
            ? (d_params.data() + off_skip + s_cc)
            : (d_eff_skip.data() + s_cc);
        CDMat skip_s(skip_ptr, C, C);
        if constexpr (std::is_same_v<Precision, double>) {
            DMat out_hid(readout_hidden_m0.data() + s_hc, H, C);
            KokkosBlas::gemm(exec, "N", "T", 1.0, first_mat, skip_s, 0.0, out_hid);
        } else {
            DMat tmp_hid(d_readout_hidden_tmp.data() + s_hc, H, C);
            KokkosBlas::gemm(exec, "N", "T", 1.0, first_mat, skip_s, 0.0, tmp_hid);
        }
    }
    if constexpr (!std::is_same_v<Precision, double>) {
        cast_double_to_precision<Precision>(
            exec, d_readout_hidden_tmp, 0, readout_hidden_m0, 0,
            static_cast<std::size_t>(S) * static_cast<std::size_t>(H) * C);
    }
}

template <typename Precision>
void sync_h1_tables_kernel(
    const ExecSpace& exec,
    int orders, int C,
    const Kokkos::View<const double*>& d_params,
    std::size_t off_h1,
    const Kokkos::View<Precision***, Kokkos::LayoutRight>& H1,
    const Kokkos::View<Precision***, Kokkos::LayoutRight>& H1_T)
{
    const std::size_t total = static_cast<std::size_t>(orders)
        * static_cast<std::size_t>(C) * static_cast<std::size_t>(C);
    Kokkos::parallel_for(
        "staged_training_sync_h1",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, total),
        KOKKOS_LAMBDA(const std::size_t idx) {
            const std::size_t cc = static_cast<std::size_t>(C) * C;
            const int l = static_cast<int>(idx / cc);
            const std::size_t rem = idx % cc;
            const int i = static_cast<int>(rem / static_cast<std::size_t>(C));
            const int j = static_cast<int>(rem % static_cast<std::size_t>(C));
            const Precision val = static_cast<Precision>(d_params(off_h1 + idx));
            H1(l, i, j) = val;
            H1_T(l, j, i) = val;
        });
}

template <typename Precision>
void sync_a1_table_kernel(
    const ExecSpace& exec,
    int W, int C,
    const Kokkos::View<const double*>& d_params,
    std::size_t off_a1_l,
    const Kokkos::View<Precision**, Kokkos::LayoutRight>& A1_l,
    const Kokkos::View<Precision**, Kokkos::LayoutRight>& A1_T_l)
{
    const std::size_t total = static_cast<std::size_t>(W) * C;
    Kokkos::parallel_for(
        "staged_training_sync_a1",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, total),
        KOKKOS_LAMBDA(const std::size_t idx) {
            const int i = static_cast<int>(idx / static_cast<std::size_t>(C));
            const int j = static_cast<int>(idx % static_cast<std::size_t>(C));
            const Precision val = static_cast<Precision>(d_params(off_a1_l + idx));
            A1_l(i, j) = val;
            A1_T_l(j, i) = val;
        });
}

void compute_row_seeds_kernel(
    const ExecSpace& exec,
    int N, double scale,
    const Kokkos::View<const int*>& row_to_node,
    const Kokkos::View<const int*>& node_to_struct,
    const Kokkos::View<const double*>& struct_seeds,
    const Kokkos::View<double*>& row_seeds)
{
    Kokkos::parallel_for(
        "staged_training_row_seeds",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, N),
        KOKKOS_LAMBDA(const int row) {
            const int node = row_to_node(row);
            row_seeds(row) = scale * struct_seeds(node_to_struct(node));
        });
}

template <typename Precision>
void readout_deriv_and_grad_kernel(
    const ExecSpace& exec,
    int N, int H, int C, double readout_scale,
    const Kokkos::View<const double*>& row_seeds,
    const Kokkos::View<const Precision*>& x_data,
    const Kokkos::View<const Precision*>& pre_data,
    const Kokkos::View<const double*>& d_params,
    std::size_t off_last,
    const Kokkos::View<Precision*>& deriv_data,
    const Kokkos::View<double*>& d_grad_accum,
    std::size_t off_linear,
    std::size_t off_last_grad)
{
    Kokkos::parallel_for(
        "staged_training_readout_deriv",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, N * H),
        KOKKOS_LAMBDA(const int idx) {
            const int row = idx / H;
            const int h = idx % H;
            const double p = static_cast<double>(pre_data(idx));
            double sig;
            if (p >= 0.0) {
                sig = 1.0 / (1.0 + Kokkos::exp(-p));
            } else {
                const double ep = Kokkos::exp(p);
                sig = ep / (1.0 + ep);
            }
            const double sc = readout_scale * row_seeds(row);
            const double last_h = d_params(off_last + static_cast<std::size_t>(h));
            deriv_data(idx) = static_cast<Precision>(
                sc * last_h * sig * (1.0 + p * (1.0 - sig)));
        });

    using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMember = typename TeamPolicy::member_type;
    if constexpr (kHostExecSpace) {
        Kokkos::parallel_for(
            "staged_training_grad_last_host",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, H),
            KOKKOS_LAMBDA(const int h) {
                double sum = 0.0;
                for (int row = 0; row < N; ++row) {
                    const double p = static_cast<double>(pre_data(row * H + h));
                    double sig;
                    if (p >= 0.0) {
                        sig = 1.0 / (1.0 + Kokkos::exp(-p));
                    } else {
                        const double ep = Kokkos::exp(p);
                        sig = ep / (1.0 + ep);
                    }
                    sum += readout_scale * row_seeds(row) * p * sig;
                }
                d_grad_accum(off_last_grad + static_cast<std::size_t>(h)) += sum;
            });
        Kokkos::parallel_for(
            "staged_training_grad_linear_host",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, C),
            KOKKOS_LAMBDA(const int c) {
                double sum = 0.0;
                for (int row = 0; row < N; ++row) {
                    sum += row_seeds(row)
                        * static_cast<double>(x_data(
                            static_cast<std::size_t>(row) * C + c));
                }
                d_grad_accum(off_linear + static_cast<std::size_t>(c)) += sum;
            });
    } else {
        Kokkos::parallel_for(
            "staged_training_grad_last_dev",
            TeamPolicy(exec, H, Kokkos::AUTO),
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int h = team.league_rank();
                double sum = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, N),
                    [&](const int row, double& lsum) {
                        const double p = static_cast<double>(pre_data(row * H + h));
                        double sig;
                        if (p >= 0.0) {
                            sig = 1.0 / (1.0 + Kokkos::exp(-p));
                        } else {
                            const double ep = Kokkos::exp(p);
                            sig = ep / (1.0 + ep);
                        }
                        lsum += readout_scale * row_seeds(row) * p * sig;
                    },
                    sum);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_grad_accum(off_last_grad + static_cast<std::size_t>(h)) += sum;
                });
            });
        Kokkos::parallel_for(
            "staged_training_grad_linear_dev",
            TeamPolicy(exec, C, Kokkos::AUTO),
            KOKKOS_LAMBDA(const TeamMember& team) {
                const int c = team.league_rank();
                double sum = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, N),
                    [&](const int row, double& lsum) {
                        lsum += row_seeds(row)
                            * static_cast<double>(x_data(
                                static_cast<std::size_t>(row) * C + c));
                    },
                    sum);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_grad_accum(off_linear + static_cast<std::size_t>(c)) += sum;
                });
            });
    }
}

template <typename Precision>
void init_dx_kernel(
    const ExecSpace& exec,
    int N, int C,
    const Kokkos::View<const double*>& row_seeds,
    const Kokkos::View<const double*>& d_params,
    std::size_t off_linear,
    const Kokkos::View<Precision*>& d_dx)
{
    const std::size_t total = static_cast<std::size_t>(N) * C;
    Kokkos::parallel_for(
        "staged_training_init_dx",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, total),
        KOKKOS_LAMBDA(const std::size_t idx) {
            const int row = static_cast<int>(idx / static_cast<std::size_t>(C));
            const int c = static_cast<int>(idx % static_cast<std::size_t>(C));
            d_dx(idx) = static_cast<Precision>(
                row_seeds(row)
                * d_params(off_linear + static_cast<std::size_t>(c)));
        });
}

template <typename Precision>
void scale_angular_slab_kernel(
    const ExecSpace& exec,
    int N, int C, int num_orders,
    const Kokkos::View<const Precision*>& src,
    const Kokkos::View<const double*>& row_seeds,
    const Kokkos::View<Precision*>& dst)
{
    const std::size_t nc = static_cast<std::size_t>(N) * C;
    Kokkos::parallel_for(
        "staged_training_scale_slab",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, nc),
        KOKKOS_LAMBDA(const std::size_t idx) {
            const int row = static_cast<int>(idx / static_cast<std::size_t>(C));
            const int c = static_cast<int>(idx % static_cast<std::size_t>(C));
            const double s = row_seeds(row);
            for (int l = 0; l < num_orders; ++l) {
                const int m_count = 2 * l + 1;
                const std::size_t base =
                    (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                     + static_cast<std::size_t>(row) * static_cast<std::size_t>(m_count))
                    * static_cast<std::size_t>(C) + static_cast<std::size_t>(c);
                for (int m = 0; m < m_count; ++m) {
                    const std::size_t pos = base
                        + static_cast<std::size_t>(m) * static_cast<std::size_t>(C);
                    dst(pos) = static_cast<Precision>(
                        static_cast<double>(src(pos)) * s);
                }
            }
        });
}

template <typename Precision>
void add_precision_to_double_kernel(
    const ExecSpace& exec,
    const Kokkos::View<const Precision*>& src,
    const Kokkos::View<double*>& dst,
    std::size_t dst_offset,
    std::size_t count)
{
    Kokkos::parallel_for(
        "staged_training_accum_p2d",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, count),
        KOKKOS_LAMBDA(const std::size_t i) {
            dst(dst_offset + i) += static_cast<double>(src(i));
        });
}

template <typename Precision>
void gemm_accumulate(
    const ExecSpace& exec,
    const char* trans_a,
    const char* trans_b,
    const Kokkos::View<const Precision**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>& a,
    const Kokkos::View<const Precision**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>& b,
    const Kokkos::View<double*>& d_grad_accum,
    std::size_t grad_offset,
    std::size_t out_rows,
    std::size_t out_cols,
    const Kokkos::View<Precision*>& d_gemm_tmp)
{
    if constexpr (std::is_same_v<Precision, double>) {
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>
            out(d_grad_accum.data() + grad_offset, out_rows, out_cols);
        KokkosBlas::gemm(exec, trans_a, trans_b, 1.0, a, b, 1.0, out);
    } else {
        Kokkos::View<Precision**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>
            tmp(d_gemm_tmp.data(), out_rows, out_cols);
        KokkosBlas::gemm(
            exec, trans_a, trans_b, Precision(1), a, b, Precision(0), tmp);
        add_precision_to_double_kernel<Precision>(
            exec, d_gemm_tmp, d_grad_accum, grad_offset, out_rows * out_cols);
    }
}

template <typename Precision>
void accumulate_product_stage_gradient(
    const ExecSpace& exec,
    int N, int C, int degrees, int out_orders, bool add_scalar_adj,
    int num_groups,
    const Kokkos::View<const int*, Kokkos::HostSpace>& g_beg,
    const Kokkos::View<const int*, Kokkos::HostSpace>& g_end,
    const Kokkos::View<const int*, Kokkos::HostSpace>& g_sp,
    int num_dev_tasks,
    const Kokkos::View<const int*>& d_tasks,
    const typename MACEKokkos<Precision>::StagedTrainingWorkspace::StageTree& tree,
    const Kokkos::View<const Precision*>& a_slab,
    const Kokkos::View<const Precision*>& inv_density,
    const Kokkos::View<const int*>& row_to_node,
    const Kokkos::View<const Precision*>& adj_slab,
    const Kokkos::View<const Precision*>& scalar_adj,
    const Kokkos::View<const double*>& row_seeds,
    const Kokkos::View<double*>& d_grad_accum,
    std::size_t grad_offset,
    Kokkos::View<double*>& d_m_fallback)
{
    const int n_in = tree.input_components;
    const int n_out = tree.output_components;
    const int n_val = tree.value_count;
    const int n_prod = tree.num_products;
    const int n_basis = tree.num_basis;
    const auto prod_dst = tree.prod_dst;
    const auto prod_left = tree.prod_left;
    const auto prod_right = tree.prod_right;
    const auto prod_coeff = tree.prod_coeff;
    const auto prod_coeff_p = tree.prod_coeff_p;
    const auto basis_out = tree.basis_out;
    const auto basis_start = tree.basis_start;
    const auto basis_width = tree.basis_width;

    if constexpr (kHostExecSpace) {
        (void)num_dev_tasks;
        (void)d_tasks;
        (void)d_m_fallback;
        (void)prod_coeff_p;
        constexpr int kVec = 8;
        constexpr int kMaxStackVal = 128;
        constexpr int kMaxStackOut = 16;
        constexpr int kMaxStackBasis = 64;
        const int n_vec_blocks = (C + kVec - 1) / kVec;
        const int total_tasks = num_groups * n_vec_blocks;
        Kokkos::parallel_for(
            "staged_training_m_grad_host",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, total_tasks),
            [=](const int task) {
                const int g = task / n_vec_blocks;
                const int cb = task % n_vec_blocks;
                const int c0 = cb * kVec;
                const int cw = std::min(kVec, C - c0);
                const int r0 = g_beg(g);
                const int r1 = g_end(g);
                const int species = g_sp(g);
                if (r1 <= r0)
                    return;

                double vals_stack[kMaxStackVal * kVec];
                double adjs_stack[kMaxStackOut * kVec];
                double acc_stack[kMaxStackBasis * kVec];
                std::vector<double> vals_heap, adjs_heap, acc_heap;
                double* vals = vals_stack;
                double* adjs = adjs_stack;
                double* acc = acc_stack;
                if (n_val > kMaxStackVal) {
                    vals_heap.resize(static_cast<std::size_t>(n_val) * kVec);
                    vals = vals_heap.data();
                }
                if (n_out > kMaxStackOut) {
                    adjs_heap.resize(static_cast<std::size_t>(n_out) * kVec);
                    adjs = adjs_heap.data();
                }
                if (n_basis > kMaxStackBasis) {
                    acc_heap.assign(static_cast<std::size_t>(n_basis) * kVec, 0.0);
                    acc = acc_heap.data();
                } else {
                    std::fill(acc, acc + static_cast<std::size_t>(n_basis) * kVec, 0.0);
                }

                for (int row = r0; row < r1; ++row) {
                    const double inv_d =
                        static_cast<double>(inv_density(row_to_node(row)));
                    const double seed = row_seeds(row);
                    int lm = 0;
                    for (int l = 0; l < degrees; ++l) {
                        const int mc = 2 * l + 1;
                        const std::size_t base =
                            (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                             + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                            * static_cast<std::size_t>(C) + static_cast<std::size_t>(c0);
                        for (int m = 0; m < mc; ++m, ++lm) {
                            const std::size_t pos = base
                                + static_cast<std::size_t>(m) * static_cast<std::size_t>(C);
                            double* dst_v = vals + static_cast<std::size_t>(lm) * kVec;
                            if (cw == kVec) {
                                for (int u = 0; u < kVec; ++u)
                                    dst_v[u] = static_cast<double>(a_slab(pos + u)) * inv_d;
                            } else {
                                for (int u = 0; u < cw; ++u)
                                    dst_v[u] = static_cast<double>(a_slab(pos + u)) * inv_d;
                            }
                        }
                    }
                    std::fill(
                        vals + static_cast<std::size_t>(n_in) * kVec,
                        vals + static_cast<std::size_t>(n_val) * kVec,
                        0.0);
                    for (int p = 0; p < n_prod; ++p) {
                        const double coeff = prod_coeff(p);
                        double* d = vals + static_cast<std::size_t>(prod_dst(p)) * kVec;
                        const double* a = vals + static_cast<std::size_t>(prod_left(p)) * kVec;
                        const double* b = vals + static_cast<std::size_t>(prod_right(p)) * kVec;
                        if (cw == kVec) {
                            for (int u = 0; u < kVec; ++u)
                                d[u] += coeff * a[u] * b[u];
                        } else {
                            for (int u = 0; u < cw; ++u)
                                d[u] += coeff * a[u] * b[u];
                        }
                    }
                    lm = 0;
                    for (int l = 0; l < out_orders; ++l) {
                        const int mc = 2 * l + 1;
                        const std::size_t base =
                            (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                             + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                            * static_cast<std::size_t>(C) + static_cast<std::size_t>(c0);
                        for (int m = 0; m < mc; ++m, ++lm) {
                            const std::size_t pos = base
                                + static_cast<std::size_t>(m) * static_cast<std::size_t>(C);
                            double* dst_a = adjs + static_cast<std::size_t>(lm) * kVec;
                            if (add_scalar_adj && lm == 0) {
                                const std::size_t spos =
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(C)
                                    + static_cast<std::size_t>(c0);
                                for (int u = 0; u < cw; ++u)
                                    dst_a[u] = (static_cast<double>(adj_slab(pos + u))
                                        + static_cast<double>(scalar_adj(spos + u))) * seed;
                            } else {
                                for (int u = 0; u < cw; ++u)
                                    dst_a[u] = static_cast<double>(adj_slab(pos + u)) * seed;
                            }
                        }
                    }
                    for (int bi = 0; bi < n_basis; ++bi) {
                        const int out = basis_out(bi);
                        const int start = basis_start(bi);
                        const int width = basis_width(bi);
                        double* dst_acc = acc + static_cast<std::size_t>(bi) * kVec;
                        for (int w = 0; w < width; ++w) {
                            const double* v = vals
                                + static_cast<std::size_t>(start + w) * kVec;
                            const double* a = adjs
                                + static_cast<std::size_t>(out + w) * kVec;
                            if (cw == kVec) {
                                for (int u = 0; u < kVec; ++u)
                                    dst_acc[u] += v[u] * a[u];
                            } else {
                                for (int u = 0; u < cw; ++u)
                                    dst_acc[u] += v[u] * a[u];
                            }
                        }
                    }
                }
                for (int bi = 0; bi < n_basis; ++bi) {
                    const std::size_t g_off = grad_offset
                        + (static_cast<std::size_t>(species) * static_cast<std::size_t>(n_basis)
                           + static_cast<std::size_t>(bi))
                          * static_cast<std::size_t>(C)
                        + static_cast<std::size_t>(c0);
                    const double* src_acc = acc + static_cast<std::size_t>(bi) * kVec;
                    for (int u = 0; u < cw; ++u)
                        d_grad_accum(g_off + static_cast<std::size_t>(u)) += src_acc[u];
                }
            });
    } else {
        (void)num_groups;
        (void)g_beg;
        (void)g_end;
        (void)g_sp;
        (void)prod_coeff;
        // Device (CUDA / HIP): warp-coalesced across 32 contiguous channels,
        // shared-memory value tree in Precision (matches primal/reverse precision
        // and runs at full FP32 rate on consumer GPUs), accumulating in Precision
        // per tile and scattering into double d_grad_accum.
        constexpr int kWarp = 32;
        const int num_tasks = num_dev_tasks;
        if (num_tasks == 0)
            return;

        using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
        using TeamMember = typename TeamPolicy::member_type;
        using ScratchViewP = Kokkos::View<
            Precision**, Kokkos::LayoutRight,
            typename TeamMember::scratch_memory_space,
            Kokkos::MemoryUnmanaged>;

        const std::size_t scratch_bytes =
            ScratchViewP::shmem_size(n_val, kWarp)
            + ScratchViewP::shmem_size(n_basis, kWarp)
            + ScratchViewP::shmem_size(n_out, kWarp)
            + 128;

        if (scratch_bytes <= 44000) {
            TeamPolicy policy(exec, num_tasks, kWarp);
            policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
            Kokkos::parallel_for(
                "staged_training_m_grad_dev_shmem",
                policy,
                KOKKOS_LAMBDA(const TeamMember& team) {
                    const int t = team.league_rank();
                    const int lane = team.team_rank();
                    const int r0 = d_tasks(t * 5 + 0);
                    const int r1 = d_tasks(t * 5 + 1);
                    const int species = d_tasks(t * 5 + 2);
                    const int c = d_tasks(t * 5 + 3) + lane;
                    const int use_atomic = d_tasks(t * 5 + 4);

                    ScratchViewP vals(team.team_scratch(0), n_val, kWarp);
                    ScratchViewP acc(team.team_scratch(0), n_basis, kWarp);
                    ScratchViewP adjs(team.team_scratch(0), n_out, kWarp);

                    if (c >= C)
                        return;

                    for (int bi = 0; bi < n_basis; ++bi)
                        acc(bi, lane) = Precision(0);

                    for (int row = r0; row < r1; ++row) {
                        const Precision inv_d = inv_density(row_to_node(row));
                        const Precision seed = static_cast<Precision>(row_seeds(row));
                        int lm = 0;
                        for (int l = 0; l < degrees; ++l) {
                            const int mc = 2 * l + 1;
                            const std::size_t base =
                                (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                                * static_cast<std::size_t>(C) + static_cast<std::size_t>(c);
                            for (int m = 0; m < mc; ++m, ++lm) {
                                vals(lm, lane) =
                                    a_slab(base + static_cast<std::size_t>(m) * C) * inv_d;
                            }
                        }
                        for (int v = n_in; v < n_val; ++v)
                            vals(v, lane) = Precision(0);
                        for (int p = 0; p < n_prod; ++p) {
                            vals(prod_dst(p), lane) += prod_coeff_p(p)
                                * vals(prod_left(p), lane)
                                * vals(prod_right(p), lane);
                        }
                        lm = 0;
                        for (int l = 0; l < out_orders; ++l) {
                            const int mc = 2 * l + 1;
                            const std::size_t base =
                                (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                                * static_cast<std::size_t>(C) + static_cast<std::size_t>(c);
                            for (int m = 0; m < mc; ++m, ++lm) {
                                Precision a =
                                    adj_slab(base + static_cast<std::size_t>(m) * C);
                                if (add_scalar_adj && lm == 0) {
                                    a += scalar_adj(static_cast<std::size_t>(row) * C + c);
                                }
                                adjs(lm, lane) = a * seed;
                            }
                        }
                        for (int bi = 0; bi < n_basis; ++bi) {
                            const int out = basis_out(bi);
                            const int start = basis_start(bi);
                            const int width = basis_width(bi);
                            Precision dot = Precision(0);
                            for (int w = 0; w < width; ++w)
                                dot += vals(start + w, lane) * adjs(out + w, lane);
                            acc(bi, lane) += dot;
                        }
                    }

                    for (int bi = 0; bi < n_basis; ++bi) {
                        const std::size_t g_off = grad_offset
                            + (static_cast<std::size_t>(species) * static_cast<std::size_t>(n_basis)
                               + static_cast<std::size_t>(bi))
                              * static_cast<std::size_t>(C)
                            + static_cast<std::size_t>(c);
                        const double val = static_cast<double>(acc(bi, lane));
                        if (use_atomic) {
                            Kokkos::atomic_add(&d_grad_accum(g_off), val);
                        } else {
                            d_grad_accum(g_off) += val;
                        }
                    }
                });
        } else {
            const std::size_t stride =
                static_cast<std::size_t>(n_val + n_basis + n_out);
            const std::size_t total_threads =
                static_cast<std::size_t>(num_tasks) * kWarp;
            const std::size_t need = total_threads * stride;
            if (d_m_fallback.extent(0) < need) {
                d_m_fallback = Kokkos::View<double*>(
                    Kokkos::view_alloc("staged_training_m_fallback", Kokkos::WithoutInitializing),
                    need);
            }
            const auto fb = d_m_fallback;
            Kokkos::parallel_for(
                "staged_training_m_grad_dev_global",
                Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
                    exec, 0, total_threads),
                KOKKOS_LAMBDA(const std::size_t tid) {
                    const int t = static_cast<int>(tid / kWarp);
                    const int lane = static_cast<int>(tid % kWarp);
                    const int r0 = d_tasks(t * 5 + 0);
                    const int r1 = d_tasks(t * 5 + 1);
                    const int species = d_tasks(t * 5 + 2);
                    const int c = d_tasks(t * 5 + 3) + lane;
                    const int use_atomic = d_tasks(t * 5 + 4);
                    if (c >= C)
                        return;

                    double* vals = fb.data() + tid * stride;
                    double* acc = vals + n_val;
                    double* adjs = acc + n_basis;

                    for (int bi = 0; bi < n_basis; ++bi)
                        acc[bi] = 0.0;

                    for (int row = r0; row < r1; ++row) {
                        const double inv_d =
                            static_cast<double>(inv_density(row_to_node(row)));
                        const double seed = row_seeds(row);
                        int lm = 0;
                        for (int l = 0; l < degrees; ++l) {
                            const int mc = 2 * l + 1;
                            const std::size_t base =
                                (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                                * static_cast<std::size_t>(C) + static_cast<std::size_t>(c);
                            for (int m = 0; m < mc; ++m, ++lm) {
                                vals[lm] = static_cast<double>(
                                    a_slab(base + static_cast<std::size_t>(m) * C)) * inv_d;
                            }
                        }
                        for (int v = n_in; v < n_val; ++v)
                            vals[v] = 0.0;
                        for (int p = 0; p < n_prod; ++p)
                            vals[prod_dst(p)] += static_cast<double>(prod_coeff_p(p))
                                * vals[prod_left(p)] * vals[prod_right(p)];
                        lm = 0;
                        for (int l = 0; l < out_orders; ++l) {
                            const int mc = 2 * l + 1;
                            const std::size_t base =
                                (static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N)
                                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(mc))
                                * static_cast<std::size_t>(C) + static_cast<std::size_t>(c);
                            for (int m = 0; m < mc; ++m, ++lm) {
                                double a = static_cast<double>(
                                    adj_slab(base + static_cast<std::size_t>(m) * C));
                                if (add_scalar_adj && lm == 0) {
                                    a += static_cast<double>(
                                        scalar_adj(static_cast<std::size_t>(row) * C + c));
                                }
                                adjs[lm] = a * seed;
                            }
                        }
                        for (int bi = 0; bi < n_basis; ++bi) {
                            const int out = basis_out(bi);
                            const int start = basis_start(bi);
                            const int width = basis_width(bi);
                            double dot = 0.0;
                            for (int w = 0; w < width; ++w)
                                dot += vals[start + w] * adjs[out + w];
                            acc[bi] += dot;
                        }
                    }

                    for (int bi = 0; bi < n_basis; ++bi) {
                        const std::size_t g_off = grad_offset
                            + (static_cast<std::size_t>(species) * static_cast<std::size_t>(n_basis)
                               + static_cast<std::size_t>(bi))
                              * static_cast<std::size_t>(C)
                            + static_cast<std::size_t>(c);
                        if (use_atomic) {
                            Kokkos::atomic_add(&d_grad_accum(g_off), acc[bi]);
                        } else {
                            d_grad_accum(g_off) += acc[bi];
                        }
                    }
                });
        }
    }
}

void optimizer_norm_and_update_kernels(
    const ExecSpace& exec,
    const std::string& optimizer,
    std::size_t trainable_count,
    const Kokkos::View<double*>& d_params,
    const Kokkos::View<const double*>& d_grad,
    const Kokkos::View<double*>& d_m1,
    const Kokkos::View<double*>& d_m2,
    const Kokkos::View<double*>& d_vmax,
    const Kokkos::View<double*>& d_mom,
    const std::vector<std::tuple<std::size_t, std::size_t, double, double>>& slices,
    int step_count,
    double beta1,
    double beta2,
    double epsilon,
    bool amsgrad,
    double momentum_coeff,
    bool nesterov,
    double clip_norm,
    double& out_grad_norm,
    double& out_clip_coeff)
{
    // Pass 1: global squared L2 norm & IEEE NaN/Inf detection in one reduction.
    double sum_sq = 0.0;
    Kokkos::parallel_reduce(
        "staged_training_grad_norm",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, 0, trainable_count),
        KOKKOS_LAMBDA(const std::size_t i, double& acc) {
            const double g = d_grad(i);
            acc += g * g;
        },
        sum_sq);
    exec.fence("staged_training_grad_norm");
    if (!std::isfinite(sum_sq))
        throw std::invalid_argument("Gradient contains non-finite values.");

    const double grad_norm = std::sqrt(sum_sq);
    if (!std::isfinite(grad_norm))
        throw std::invalid_argument("The global gradient norm is non-finite.");

    double clip_coeff = 1.0;
    if (clip_norm > 0.0 && grad_norm > clip_norm)
        clip_coeff = clip_norm / grad_norm;

    out_grad_norm = grad_norm;
    out_clip_coeff = clip_coeff;

    const bool is_sgd = (optimizer == "sgd");
    const bool is_adamw = (optimizer == "adamw");
    const double inv_bias1 = is_sgd ? 1.0 : 1.0 / (1.0 - std::pow(beta1, step_count));
    const double inv_bias2 = is_sgd ? 1.0 : 1.0 / (1.0 - std::pow(beta2, step_count));
    const double one_m_b1 = 1.0 - beta1;
    const double one_m_b2 = 1.0 - beta2;

    for (const auto& [off, len, lr, wd] : slices) {
        if (len == 0)
            continue;
        auto range = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>(
            exec, off, off + len);
        if (is_sgd) {
            const bool has_mom = (momentum_coeff != 0.0);
            const bool first_step = (step_count == 1);
            Kokkos::parallel_for(
                "staged_training_opt_sgd", range,
                KOKKOS_LAMBDA(const std::size_t i) {
                    double g = d_grad(i) * clip_coeff;
                    if (wd != 0.0)
                        g += wd * d_params(i);
                    if (has_mom) {
                        const double b = first_step ? g : (d_mom(i) * momentum_coeff + g);
                        d_mom(i) = b;
                        g = nesterov ? (g + momentum_coeff * b) : b;
                    }
                    d_params(i) -= lr * g;
                });
        } else if (is_adamw && !amsgrad) {
            const double decay_mult = 1.0 - lr * wd;
            const double step_size = lr * inv_bias1;
            Kokkos::parallel_for(
                "staged_training_opt_adamw", range,
                KOKKOS_LAMBDA(const std::size_t i) {
                    const double g = d_grad(i) * clip_coeff;
                    const double m1 = beta1 * d_m1(i) + one_m_b1 * g;
                    const double m2 = beta2 * d_m2(i) + one_m_b2 * g * g;
                    d_m1(i) = m1;
                    d_m2(i) = m2;
                    d_params(i) = d_params(i) * decay_mult
                        - step_size * m1 / (Kokkos::sqrt(m2 * inv_bias2) + epsilon);
                });
        } else if (!is_adamw && !amsgrad && wd == 0.0) {
            const double step_size = lr * inv_bias1;
            Kokkos::parallel_for(
                "staged_training_opt_adam", range,
                KOKKOS_LAMBDA(const std::size_t i) {
                    const double g = d_grad(i) * clip_coeff;
                    const double m1 = beta1 * d_m1(i) + one_m_b1 * g;
                    const double m2 = beta2 * d_m2(i) + one_m_b2 * g * g;
                    d_m1(i) = m1;
                    d_m2(i) = m2;
                    d_params(i) -= step_size * m1 / (Kokkos::sqrt(m2 * inv_bias2) + epsilon);
                });
        } else {
            const double decay_mult = is_adamw ? (1.0 - lr * wd) : 1.0;
            const double step_size = lr * inv_bias1;
            Kokkos::parallel_for(
                "staged_training_opt_adam_gen", range,
                KOKKOS_LAMBDA(const std::size_t i) {
                    double p = d_params(i);
                    double g = d_grad(i) * clip_coeff;
                    if (is_adamw && wd != 0.0) {
                        p *= decay_mult;
                    } else if (!is_adamw && wd != 0.0) {
                        g += wd * p;
                    }
                    const double m1 = beta1 * d_m1(i) + one_m_b1 * g;
                    const double m2 = beta2 * d_m2(i) + one_m_b2 * g * g;
                    d_m1(i) = m1;
                    d_m2(i) = m2;
                    double denom_m = m2;
                    if (amsgrad) {
                        const double vm = d_vmax(i) > m2 ? d_vmax(i) : m2;
                        d_vmax(i) = vm;
                        denom_m = vm;
                    }
                    d_params(i) = p - step_size * m1
                        / (Kokkos::sqrt(denom_m * inv_bias2) + epsilon);
                });
        }
    }
}

} // namespace

template <typename Precision>
void MACEKokkos<Precision>::staged_training_sync_live_tables_from_device(
    const bool readout_only)
{
    auto& ws = *staged_training_workspace;
    const auto& exec = factorized_execution_space;
    const std::size_t active =
        readout_only ? ws.readout_param_count : ws.full_param_count;

    if constexpr (!std::is_same_v<Precision, double>) {
        cast_double_to_precision<Precision>(
            exec, ws.d_params, 0, ws.d_params_p, 0, active);
    }

    sync_readout_tables_kernel<Precision>(
        exec, ws.num_elements, ws.readout_hidden, ws.channels, ws.composite,
        ws.d_params, ws.off_linear, ws.off_first, ws.off_last,
        ws.off_skip, ws.off_h2_m1, ws.off_h1,
        ws.d_eff_linear, ws.d_eff_skip,
        ws.d_readout_m1_tmp, ws.d_readout_hidden_tmp,
        foundation_pipeline_readout_m0,
        foundation_pipeline_readout_hidden_m0,
        foundation_pipeline_readout_m1,
        foundation_pipeline_readout_last);

    if (!readout_only) {
        const std::size_t C = static_cast<std::size_t>(ws.channels);
        const std::size_t S = static_cast<std::size_t>(ws.num_elements);
        cast_double_to_precision<Precision>(
            exec, ws.d_params, ws.off_m0,
            foundation_pipeline_m0_weights, 0,
            S * static_cast<std::size_t>(ws.m0_tree.num_basis) * C);
        cast_double_to_precision<Precision>(
            exec, ws.d_params, ws.off_m1,
            foundation_pipeline_m1_weights, 0,
            S * static_cast<std::size_t>(ws.m1_tree.num_basis) * C);
        sync_h1_tables_kernel<Precision>(
            exec, ws.orders, ws.channels, ws.d_params, ws.off_h1,
            H1_weights, H1_weights_trans);
        for (int l = 0; l < ws.degrees; ++l) {
            sync_a1_table_kernel<Precision>(
                exec,
                static_cast<int>(ws.a1_widths[static_cast<std::size_t>(l)]),
                ws.channels,
                ws.d_params,
                ws.off_a1[static_cast<std::size_t>(l)],
                A1_weights(l),
                A1_weights_trans(l));
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_init(
    const std::span<const double> full_params)
{
    if (use_foundation_adjoint_reuse()
            || foundation_pipeline_tiled_plan_active
            || !foundation_pipeline_modules[0])
        throw std::invalid_argument(
            "Staged training requires full retention on an untiled walk.");
    if (foundation_pipeline_payload_json.empty())
        throw std::invalid_argument(
            "Staged training requires a foundation pipeline payload.");

    if (!staged_training_workspace)
        staged_training_workspace.reset(new StagedTrainingWorkspace());
    auto& ws = *staged_training_workspace;
    const auto& exec = factorized_execution_space;

    ws.channels = num_channels;
    ws.num_elements = static_cast<int>(atomic_numbers_host.size());
    ws.readout_hidden = foundation_stage_topology.readout_hidden;
    ws.orders = L_max + 1;
    ws.degrees = l_max + 1;
    ws.composite = (h1_affine_mode == symmetrix::h1_affine::Mode::m0_composite);
    ws.readout_scale = foundation_readout_mlp_scale;

    const auto payload = nlohmann::json::parse(foundation_pipeline_payload_json);
    const auto& stages = payload.at("stages");
    parse_stage_tree<Precision>(exec, stages.at("M0"), ws.m0_tree, "staged_training_m0");
    parse_stage_tree<Precision>(exec, stages.at("M1"), ws.m1_tree, "staged_training_m1");

    const std::size_t C = static_cast<std::size_t>(ws.channels);
    const std::size_t S = static_cast<std::size_t>(ws.num_elements);
    const std::size_t H = static_cast<std::size_t>(ws.readout_hidden);

    ws.off_linear = 0;
    ws.off_first = ws.off_linear + C;
    ws.off_last = ws.off_first + H * C;
    ws.readout_param_count = ws.off_last + H;

    ws.off_skip = ws.readout_param_count;
    ws.off_h2_m1 = ws.off_skip + S * C * C;
    ws.off_m0 = ws.off_h2_m1 + C * C;
    ws.off_m1 = ws.off_m0 + S * static_cast<std::size_t>(ws.m0_tree.num_basis) * C;
    ws.off_h1 = ws.off_m1 + S * static_cast<std::size_t>(ws.m1_tree.num_basis) * C;

    std::size_t cursor = ws.off_h1 + static_cast<std::size_t>(ws.orders) * C * C;
    ws.off_a1.resize(static_cast<std::size_t>(ws.degrees));
    ws.a1_widths.resize(static_cast<std::size_t>(ws.degrees));
    ws.max_gemm_elems = std::max<std::size_t>(H * C, C * C);
    for (int l = 0; l < ws.degrees; ++l) {
        const std::size_t w = A1_weights(l).extent(0);
        ws.off_a1[static_cast<std::size_t>(l)] = cursor;
        ws.a1_widths[static_cast<std::size_t>(l)] = w;
        ws.max_gemm_elems = std::max(ws.max_gemm_elems, w * C);
        cursor += w * C;
    }
    ws.full_param_count = cursor;

    if (full_params.size() != ws.full_param_count)
        throw std::invalid_argument(
            "Staged training initial parameter count mismatch: got "
            + std::to_string(full_params.size()) + ", expected "
            + std::to_string(ws.full_param_count) + ".");

    for (const double v : full_params)
        if (!std::isfinite(v))
            throw std::invalid_argument(
                "Staged training initial parameter contains non-finite value.");

    ws.d_params = Kokkos::View<double*>(
        Kokkos::view_alloc("staged_training_params", Kokkos::WithoutInitializing),
        ws.full_param_count);
    ws.d_grad_accum = Kokkos::View<double*>(
        "staged_training_grad_accum", ws.full_param_count);
    if constexpr (!std::is_same_v<Precision, double>) {
        ws.d_params_p = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_params_p", Kokkos::WithoutInitializing),
            ws.full_param_count);
        ws.d_gemm_tmp = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_gemm_tmp", Kokkos::WithoutInitializing),
            ws.max_gemm_elems);
        ws.d_readout_m1_tmp = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_ro_m1_tmp", Kokkos::WithoutInitializing),
            H * C);
        ws.d_readout_hidden_tmp = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_ro_hid_tmp", Kokkos::WithoutInitializing),
            S * H * C);
    }
    if (!ws.composite) {
        ws.d_eff_skip = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_eff_skip", Kokkos::WithoutInitializing),
            S * C * C);
        ws.d_eff_linear = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_eff_linear", Kokkos::WithoutInitializing),
            C);
    }

    Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        host_params(full_params.data(), ws.full_param_count);
    Kokkos::deep_copy(exec, ws.d_params, host_params);
    if constexpr (!std::is_same_v<Precision, double>) {
        cast_double_to_precision<Precision>(
            exec, ws.d_params, 0, ws.d_params_p, 0, ws.full_param_count);
    }
    ws.initialized = true;
    exec.fence("staged_training_init");
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_sync_weights(
    const std::span<const double> flat_params,
    const bool readout_only)
{
    if (!foundation_pipeline_modules[0])
        throw std::invalid_argument("Staged training requires a loaded bundle.");
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");

    auto& ws = *staged_training_workspace;
    const std::size_t expected =
        readout_only ? ws.readout_param_count : ws.full_param_count;
    if (flat_params.size() != expected)
        throw std::invalid_argument(
            "Staged training parameter count mismatch: got "
            + std::to_string(flat_params.size()) + ", expected "
            + std::to_string(expected) + ".");

    for (const double v : flat_params)
        if (!std::isfinite(v))
            throw std::invalid_argument(
                "Staged training parameter contains non-finite value.");

    const auto& exec = factorized_execution_space;
    Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        host_params(flat_params.data(), expected);
    Kokkos::deep_copy(
        exec,
        Kokkos::subview(ws.d_params, std::pair<std::size_t, std::size_t>(0, expected)),
        host_params);
    staged_training_sync_live_tables_from_device(readout_only);
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_read_params(
    const bool readout_only,
    const std::span<double> out_params)
{
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");
    auto& ws = *staged_training_workspace;
    const std::size_t expected =
        readout_only ? ws.readout_param_count : ws.full_param_count;
    if (out_params.size() != expected)
        throw std::invalid_argument("Staged training parameter buffer size mismatch.");
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        host_out(out_params.data(), expected);
    Kokkos::deep_copy(
        factorized_execution_space,
        host_out,
        Kokkos::subview(ws.d_params, std::pair<std::size_t, std::size_t>(0, expected)));
    factorized_execution_space.fence("staged_training_read_params");
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_reset_optimizer_state()
{
    if (!staged_training_workspace)
        return;
    auto& ws = *staged_training_workspace;
    ws.d_first_moment = {};
    ws.d_second_moment = {};
    ws.d_max_second_moment = {};
    ws.d_momentum = {};
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_set_optimizer_buffer(
    const std::string& state_name,
    const std::span<const double> values)
{
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");
    auto& ws = *staged_training_workspace;
    Kokkos::View<double*>* target = nullptr;
    if (state_name == "first_moment")
        target = &ws.d_first_moment;
    else if (state_name == "second_moment")
        target = &ws.d_second_moment;
    else if (state_name == "max_second_moment")
        target = &ws.d_max_second_moment;
    else if (state_name == "momentum")
        target = &ws.d_momentum;
    else
        throw std::invalid_argument("Unknown optimizer state buffer: " + state_name);

    if (target->extent(0) != values.size()) {
        *target = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_" + state_name, Kokkos::WithoutInitializing),
            values.size());
    }
    Kokkos::deep_copy(
        factorized_execution_space,
        *target,
        Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            values.data(), values.size()));
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_get_optimizer_buffer(
    const std::string& state_name,
    const std::span<double> out_values)
{
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");
    auto& ws = *staged_training_workspace;
    Kokkos::View<double*>* source = nullptr;
    if (state_name == "first_moment")
        source = &ws.d_first_moment;
    else if (state_name == "second_moment")
        source = &ws.d_second_moment;
    else if (state_name == "max_second_moment")
        source = &ws.d_max_second_moment;
    else if (state_name == "momentum")
        source = &ws.d_momentum;
    else
        throw std::invalid_argument("Unknown optimizer state buffer: " + state_name);

    if (source->extent(0) != out_values.size())
        throw std::invalid_argument(
            "Optimizer state buffer size mismatch for " + state_name);
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            out_values.data(), out_values.size()),
        *source);
    factorized_execution_space.fence("staged_training_get_optimizer_buffer");
}

template <typename Precision>
std::pair<double, double> MACEKokkos<Precision>::staged_training_device_optimizer_step(
    const std::string& optimizer,
    const bool readout_only,
    const std::vector<std::tuple<std::size_t, std::size_t, double, double>>& slices,
    const int step_count,
    const double beta1,
    const double beta2,
    const double epsilon,
    const bool amsgrad,
    const double momentum_coeff,
    const bool nesterov,
    const double clip_norm)
{
    if (!foundation_pipeline_modules[0])
        throw std::invalid_argument("Staged training requires a loaded bundle.");
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");

    auto& ws = *staged_training_workspace;
    const std::size_t count =
        readout_only ? ws.readout_param_count : ws.full_param_count;
    const auto& exec = factorized_execution_space;

    const bool is_sgd = (optimizer == "sgd");
    if (is_sgd) {
        if (momentum_coeff != 0.0 && ws.d_momentum.extent(0) != count) {
            ws.d_momentum = Kokkos::View<double*>("staged_training_momentum", count);
        }
    } else {
        if (ws.d_first_moment.extent(0) != count)
            ws.d_first_moment = Kokkos::View<double*>("staged_training_first_moment", count);
        if (ws.d_second_moment.extent(0) != count)
            ws.d_second_moment = Kokkos::View<double*>("staged_training_second_moment", count);
        if (amsgrad && ws.d_max_second_moment.extent(0) != count)
            ws.d_max_second_moment = Kokkos::View<double*>("staged_training_max_second_moment", count);
    }

    double grad_norm = 0.0;
    double clip_coeff = 1.0;
    optimizer_norm_and_update_kernels(
        exec, optimizer, count,
        ws.d_params, ws.d_grad_accum,
        ws.d_first_moment, ws.d_second_moment, ws.d_max_second_moment, ws.d_momentum,
        slices, step_count, beta1, beta2, epsilon, amsgrad,
        momentum_coeff, nesterov, clip_norm,
        grad_norm, clip_coeff);

    staged_training_sync_live_tables_from_device(readout_only);
    return {grad_norm, clip_coeff};
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_zero_gradients(
    const bool readout_only)
{
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");
    auto& ws = *staged_training_workspace;
    const std::size_t count =
        readout_only ? ws.readout_param_count : ws.full_param_count;
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::subview(ws.d_grad_accum, std::pair<std::size_t, std::size_t>(0, count)),
        0.0);
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_accumulate_gradients(
    const bool readout_only,
    const std::span<const double> struct_seeds,
    const std::span<const std::int64_t> atom_offsets,
    const double scale)
{
    if (use_foundation_adjoint_reuse()
            || foundation_pipeline_tiled_plan_active
            || !foundation_pipeline_modules[0])
        throw std::invalid_argument(
            "Staged training requires full retention on an untiled walk.");
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");

    auto& ws = *staged_training_workspace;
    const int num_structs = static_cast<int>(struct_seeds.size());
    if (atom_offsets.size() != static_cast<std::size_t>(num_structs) + 1)
        throw std::invalid_argument(
            "Staged training atom_offsets size must equal len(struct_seeds) + 1.");
    const int N = static_cast<int>(atom_offsets.back());
    if (N <= 0 || num_structs <= 0)
        return;
    if (static_cast<std::size_t>(N) > foundation_pipeline_row_to_node.extent(0))
        throw std::invalid_argument(
            "Staged training node count exceeds retained foundation state.");

    const auto& exec = factorized_execution_space;
    const int C = ws.channels;
    const int H = ws.readout_hidden;

    if (static_cast<std::size_t>(num_structs) > ws.cap_structs) {
        ws.cap_structs = static_cast<std::size_t>(num_structs);
        ws.d_struct_seeds = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_struct_seeds", Kokkos::WithoutInitializing),
            ws.cap_structs);
    }
    if (static_cast<std::size_t>(N) > ws.cap_nodes) {
        ws.cap_nodes = static_cast<std::size_t>(N);
        const std::size_t cn = ws.cap_nodes;
        ws.d_row_seeds = Kokkos::View<double*>(
            Kokkos::view_alloc("staged_training_row_seeds", Kokkos::WithoutInitializing), cn);
        if (!ws.composite) {
            ws.d_x = Kokkos::View<Precision*>(
                Kokkos::view_alloc("staged_training_x", Kokkos::WithoutInitializing), cn * C);
            ws.d_dx = Kokkos::View<Precision*>(
                Kokkos::view_alloc("staged_training_dx", Kokkos::WithoutInitializing), cn * C);
        }
        ws.d_hidden = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_hidden", Kokkos::WithoutInitializing), cn * C);
        ws.d_pre = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_pre", Kokkos::WithoutInitializing), cn * H);
        ws.d_deriv = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_deriv", Kokkos::WithoutInitializing), cn * H);
        ws.d_dh = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_dh", Kokkos::WithoutInitializing), cn * C);
        ws.d_scaled_adj = Kokkos::View<Precision*>(
            Kokkos::view_alloc("staged_training_scaled_adj", Kokkos::WithoutInitializing),
            cn * static_cast<std::size_t>(ws.degrees * ws.degrees) * C);
    }

    const bool offsets_match =
        ws.cached_graph_gen == factorized_prepared_graph_generation
        && ws.cached_atom_offsets.size() == atom_offsets.size()
        && std::equal(
            atom_offsets.begin(), atom_offsets.end(), ws.cached_atom_offsets.begin());
    if (!offsets_match) {
        std::vector<int> n2s(static_cast<std::size_t>(N));
        for (int s = 0; s < num_structs; ++s) {
            const std::int64_t b = atom_offsets[static_cast<std::size_t>(s)];
            const std::int64_t e = atom_offsets[static_cast<std::size_t>(s) + 1];
            for (std::int64_t i = b; i < e; ++i)
                n2s[static_cast<std::size_t>(i)] = s;
        }
        upload_host_vector(exec, ws.d_node_to_struct, "staged_training_n2s", n2s);
        ws.cached_graph_gen = factorized_prepared_graph_generation;
        ws.cached_atom_offsets.assign(atom_offsets.begin(), atom_offsets.end());
    }

    Kokkos::deep_copy(
        exec,
        Kokkos::subview(
            ws.d_struct_seeds,
            std::pair<std::size_t, std::size_t>(0, static_cast<std::size_t>(num_structs))),
        Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            struct_seeds.data(), static_cast<std::size_t>(num_structs)));

    compute_row_seeds_kernel(
        exec, N, scale,
        foundation_pipeline_row_to_node, ws.d_node_to_struct,
        ws.d_struct_seeds, ws.d_row_seeds);

    using PMat = Kokkos::View<Precision**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;
    using CPMat = Kokkos::View<const Precision**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;

    const Precision* params_p_ptr = nullptr;
    if constexpr (std::is_same_v<Precision, double>) {
        params_p_ptr = ws.d_params.data();
    } else {
        params_p_ptr = ws.d_params_p.data();
    }

    CPMat m0_mat(foundation_pipeline_m0.data(), N, C);
    CPMat m1_mat(foundation_pipeline_m1.data(), N, C);
    CPMat first_mat(params_p_ptr + ws.off_first, H, C);
    CPMat h2_m1_mat(params_p_ptr + ws.off_h2_m1, C, C);

    const Precision* x_ptr = foundation_pipeline_m0.data();
    if (!ws.composite) {
        CPMat h1_0_mat(params_p_ptr + ws.off_h1, C, C);
        PMat x_out(ws.d_x.data(), N, C);
        KokkosBlas::gemm(exec, "N", "N", Precision(1), m0_mat, h1_0_mat, Precision(0), x_out);
        x_ptr = ws.d_x.data();
    }
    CPMat x_mat(x_ptr, N, C);

    PMat hidden_mat(ws.d_hidden.data(), N, C);
    KokkosBlas::gemm(exec, "N", "N", Precision(1), m1_mat, h2_m1_mat, Precision(0), hidden_mat);
    const std::size_t num_groups = foundation_pipeline_row_group_types.size();
    for (std::size_t g = 0; g < num_groups; ++g) {
        const int r0 = foundation_pipeline_row_group_offsets[g];
        const int r1 = foundation_pipeline_row_group_offsets[g + 1];
        const int ng = r1 - r0;
        if (ng <= 0)
            continue;
        const int sp = foundation_pipeline_row_group_types[g];
        const std::size_t sp_off = ws.off_skip
            + static_cast<std::size_t>(sp) * static_cast<std::size_t>(C) * C;
        CPMat x_g(x_ptr + static_cast<std::size_t>(r0) * C, ng, C);
        CPMat skip_s(params_p_ptr + sp_off, C, C);
        PMat hid_g(ws.d_hidden.data() + static_cast<std::size_t>(r0) * C, ng, C);
        KokkosBlas::gemm(exec, "N", "N", Precision(1), x_g, skip_s, Precision(1), hid_g);
    }

    PMat pre_mat(ws.d_pre.data(), N, H);
    KokkosBlas::gemm(exec, "N", "T", Precision(1), hidden_mat, first_mat, Precision(0), pre_mat);

    Kokkos::View<const Precision*> x_view =
        ws.composite ? Kokkos::View<const Precision*>(foundation_pipeline_m0)
                     : Kokkos::View<const Precision*>(ws.d_x);
    readout_deriv_and_grad_kernel<Precision>(
        exec, N, H, C, ws.readout_scale,
        ws.d_row_seeds, x_view, ws.d_pre,
        ws.d_params, ws.off_last,
        ws.d_deriv, ws.d_grad_accum,
        ws.off_linear, ws.off_last);

    CPMat deriv_mat(ws.d_deriv.data(), N, H);
    CPMat hidden_cmat(ws.d_hidden.data(), N, C);
    gemm_accumulate<Precision>(
        exec, "T", "N", deriv_mat, hidden_cmat,
        ws.d_grad_accum, ws.off_first, H, C, ws.d_gemm_tmp);

    if (readout_only)
        return;

    PMat dh_mat(ws.d_dh.data(), N, C);
    KokkosBlas::gemm(exec, "N", "N", Precision(1), deriv_mat, first_mat, Precision(0), dh_mat);

    CPMat dh_cmat(ws.d_dh.data(), N, C);
    gemm_accumulate<Precision>(
        exec, "T", "N", m1_mat, dh_cmat,
        ws.d_grad_accum, ws.off_h2_m1, C, C, ws.d_gemm_tmp);

    if (!ws.composite) {
        init_dx_kernel<Precision>(
            exec, N, C, ws.d_row_seeds, ws.d_params, ws.off_linear, ws.d_dx);
    }
    for (std::size_t g = 0; g < num_groups; ++g) {
        const int r0 = foundation_pipeline_row_group_offsets[g];
        const int r1 = foundation_pipeline_row_group_offsets[g + 1];
        const int ng = r1 - r0;
        if (ng <= 0)
            continue;
        const int sp = foundation_pipeline_row_group_types[g];
        const std::size_t sp_off = ws.off_skip
            + static_cast<std::size_t>(sp) * static_cast<std::size_t>(C) * C;
        CPMat x_g(x_ptr + static_cast<std::size_t>(r0) * C, ng, C);
        CPMat dh_g(ws.d_dh.data() + static_cast<std::size_t>(r0) * C, ng, C);
        gemm_accumulate<Precision>(
            exec, "T", "N", x_g, dh_g,
            ws.d_grad_accum, sp_off, C, C, ws.d_gemm_tmp);
        if (!ws.composite) {
            CPMat skip_s(params_p_ptr + sp_off, C, C);
            PMat dx_g(ws.d_dx.data() + static_cast<std::size_t>(r0) * C, ng, C);
            KokkosBlas::gemm(
                exec, "N", "T", Precision(1), dh_g, skip_s, Precision(1), dx_g);
        }
    }

    scale_angular_slab_kernel<Precision>(
        exec, N, C, ws.orders,
        foundation_pipeline_h1_adj, ws.d_row_seeds, ws.d_scaled_adj);
    for (int l = 0; l < ws.orders; ++l) {
        const std::size_t nm = static_cast<std::size_t>(N) * static_cast<std::size_t>(2 * l + 1);
        const std::size_t slab_off =
            static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N) * C;
        CPMat m_shell(foundation_pipeline_m0.data() + slab_off, nm, C);
        CPMat h_adj_shell(ws.d_scaled_adj.data() + slab_off, nm, C);
        const std::size_t h1_off = ws.off_h1
            + static_cast<std::size_t>(l) * static_cast<std::size_t>(C) * C;
        gemm_accumulate<Precision>(
            exec, "T", "N", m_shell, h_adj_shell,
            ws.d_grad_accum, h1_off, C, C, ws.d_gemm_tmp);
        if (!ws.composite && l == 0) {
            CPMat dx_cmat(ws.d_dx.data(), N, C);
            gemm_accumulate<Precision>(
                exec, "T", "N", m0_mat, dx_cmat,
                ws.d_grad_accum, h1_off, C, C, ws.d_gemm_tmp);
        }
    }

    scale_angular_slab_kernel<Precision>(
        exec, N, C, ws.degrees,
        foundation_pipeline_a1_adj, ws.d_row_seeds, ws.d_scaled_adj);
    std::size_t phi_offset = 0;
    for (int l = 0; l < ws.degrees; ++l) {
        const std::size_t nm = static_cast<std::size_t>(N) * static_cast<std::size_t>(2 * l + 1);
        const std::size_t w = ws.a1_widths[static_cast<std::size_t>(l)];
        const std::size_t a1_slab_off =
            static_cast<std::size_t>(l * l) * static_cast<std::size_t>(N) * C;
        CPMat phi_shell(foundation_pipeline_phi1.data() + phi_offset, nm, w);
        CPMat a1_adj_shell(ws.d_scaled_adj.data() + a1_slab_off, nm, C);
        gemm_accumulate<Precision>(
            exec, "T", "N", phi_shell, a1_adj_shell,
            ws.d_grad_accum, ws.off_a1[static_cast<std::size_t>(l)], w, C, ws.d_gemm_tmp);
        phi_offset += nm * w;
    }

    const bool m_tasks_match =
        ws.cached_m_tasks_gen == factorized_prepared_graph_generation
        && ws.cached_group_offsets == foundation_pipeline_row_group_offsets
        && ws.cached_group_types == foundation_pipeline_row_group_types;
    if (!m_tasks_match) {
        const std::size_t ng_total = foundation_pipeline_row_group_types.size();
        if constexpr (kHostExecSpace) {
            ws.h_group_beg = Kokkos::View<int*, Kokkos::HostSpace>("h_g_beg", ng_total);
            ws.h_group_end = Kokkos::View<int*, Kokkos::HostSpace>("h_g_end", ng_total);
            ws.h_group_sp = Kokkos::View<int*, Kokkos::HostSpace>("h_g_sp", ng_total);
            for (std::size_t g = 0; g < ng_total; ++g) {
                ws.h_group_beg(g) = foundation_pipeline_row_group_offsets[g];
                ws.h_group_end(g) = foundation_pipeline_row_group_offsets[g + 1];
                ws.h_group_sp(g) = foundation_pipeline_row_group_types[g];
            }
            ws.cached_m_task_count = 0;
        } else {
            constexpr int kWarp = 32;
            const int c_tiles = (C + kWarp - 1) / kWarp;
            std::vector<int> task_ints;
            int n_tasks = 0;
            for (std::size_t g = 0; g < ng_total; ++g) {
                const int r0 = foundation_pipeline_row_group_offsets[g];
                const int r1 = foundation_pipeline_row_group_offsets[g + 1];
                const int ng = r1 - r0;
                if (ng <= 0)
                    continue;
                const int sp = foundation_pipeline_row_group_types[g];
                const int row_tiles = ng <= 16 ? 1 : std::min(16, (ng + 7) / 8);
                const int r_step = (ng + row_tiles - 1) / row_tiles;
                for (int rt = 0; rt < row_tiles; ++rt) {
                    const int tb = r0 + rt * r_step;
                    const int te = std::min(r1, tb + r_step);
                    if (te <= tb)
                        continue;
                    for (int ct = 0; ct < c_tiles; ++ct) {
                        task_ints.push_back(tb);
                        task_ints.push_back(te);
                        task_ints.push_back(sp);
                        task_ints.push_back(ct * kWarp);
                        task_ints.push_back(row_tiles > 1 ? 1 : 0);
                        ++n_tasks;
                    }
                }
            }
            upload_host_vector(exec, ws.d_m_tasks, "staged_training_m_tasks", task_ints);
            ws.cached_m_task_count = n_tasks;
        }
        ws.cached_m_tasks_gen = factorized_prepared_graph_generation;
        ws.cached_group_offsets = foundation_pipeline_row_group_offsets;
        ws.cached_group_types = foundation_pipeline_row_group_types;
    }

    accumulate_product_stage_gradient<Precision>(
        exec, N, C, ws.degrees, ws.orders, /*add_scalar_adj=*/true,
        static_cast<int>(foundation_pipeline_row_group_types.size()),
        ws.h_group_beg, ws.h_group_end, ws.h_group_sp,
        ws.cached_m_task_count, ws.d_m_tasks,
        ws.m0_tree,
        foundation_pipeline_a0,
        foundation_pipeline_inverse_density0,
        foundation_pipeline_row_to_node,
        foundation_pipeline_m0_adj,
        foundation_pipeline_m0_scalar_adj,
        ws.d_row_seeds,
        ws.d_grad_accum,
        ws.off_m0,
        ws.d_m_fallback);

    accumulate_product_stage_gradient<Precision>(
        exec, N, C, ws.degrees, /*out_orders=*/1, /*add_scalar_adj=*/false,
        static_cast<int>(foundation_pipeline_row_group_types.size()),
        ws.h_group_beg, ws.h_group_end, ws.h_group_sp,
        ws.cached_m_task_count, ws.d_m_tasks,
        ws.m1_tree,
        foundation_pipeline_a1,
        foundation_pipeline_inverse_density1,
        foundation_pipeline_row_to_node,
        foundation_pipeline_m1_adj,
        foundation_pipeline_m0_scalar_adj,
        ws.d_row_seeds,
        ws.d_grad_accum,
        ws.off_m1,
        ws.d_m_fallback);
}

template <typename Precision>
void MACEKokkos<Precision>::staged_training_read_gradients(
    const bool readout_only,
    const std::span<double> out_grad)
{
    if (!staged_training_workspace || !staged_training_workspace->initialized)
        throw std::invalid_argument("Staged training workspace is not initialized.");
    auto& ws = *staged_training_workspace;
    const std::size_t expected =
        readout_only ? ws.readout_param_count : ws.full_param_count;
    if (out_grad.size() != expected)
        throw std::invalid_argument(
            "Staged training output gradient buffer size mismatch.");

    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        host_out(out_grad.data(), expected);
    Kokkos::deep_copy(
        factorized_execution_space,
        host_out,
        Kokkos::subview(
            ws.d_grad_accum, std::pair<std::size_t, std::size_t>(0, expected)));
    factorized_execution_space.fence("staged_training_read_gradients");
}

template class MACEKokkos<float>;
template class MACEKokkos<double>;
