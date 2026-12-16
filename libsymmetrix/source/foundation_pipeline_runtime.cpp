#include "foundation_pipeline_runtime.hpp"

#include "foundation_pipeline_packet.hpp"
#include "mace_kokkos.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace symmetrix::foundation_pipeline {
namespace {

std::uint32_t rotate_right(const std::uint32_t value, const unsigned count)
{
    return (value >> count) | (value << (32-count));
}

std::string sha256_hex(const std::string& bytes)
{
    static constexpr std::array<std::uint32_t,64> constants = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::uint32_t state[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::vector<std::uint8_t> padded(bytes.begin(), bytes.end());
    const std::uint64_t bit_count = static_cast<std::uint64_t>(padded.size())*8u;
    padded.push_back(0x80);
    while (padded.size()%64 != 56)
        padded.push_back(0);
    for (int shift=56; shift>=0; shift-=8)
        padded.push_back(static_cast<std::uint8_t>(bit_count >> shift));
    for (std::size_t block=0; block<padded.size(); block+=64) {
        std::uint32_t words[64];
        for (int i=0; i<16; ++i)
            words[i] = static_cast<std::uint32_t>(padded[block+4*i]) << 24
                | static_cast<std::uint32_t>(padded[block+4*i+1]) << 16
                | static_cast<std::uint32_t>(padded[block+4*i+2]) << 8
                | static_cast<std::uint32_t>(padded[block+4*i+3]);
        for (int i=16; i<64; ++i) {
            const std::uint32_t s0 = rotate_right(words[i-15],7)
                ^rotate_right(words[i-15],18)^(words[i-15] >> 3);
            const std::uint32_t s1 = rotate_right(words[i-2],17)
                ^rotate_right(words[i-2],19)^(words[i-2] >> 10);
            words[i] = words[i-16]+s0+words[i-7]+s1;
        }
        std::uint32_t a=state[0],b=state[1],c=state[2],d=state[3],
            e=state[4],f=state[5],g=state[6],h=state[7];
        for (int i=0; i<64; ++i) {
            const std::uint32_t s1 = rotate_right(e,6)^rotate_right(e,11)^rotate_right(e,25);
            const std::uint32_t choice = (e&f)^(~e&g);
            const std::uint32_t t1 = h+s1+choice+constants[i]+words[i];
            const std::uint32_t s0 = rotate_right(a,2)^rotate_right(a,13)^rotate_right(a,22);
            const std::uint32_t majority = (a&b)^(a&c)^(b&c);
            const std::uint32_t t2 = s0+majority;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    }
    static const char* hex = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (const std::uint32_t word : state)
        for (int shift=28; shift>=0; shift-=4)
            result.push_back(hex[(word >> shift)&0xf]);
    return result;
}

} // namespace

std::string foundation_sha256_hex(const std::string& bytes)
{
    return sha256_hex(bytes);
}

} // namespace symmetrix::foundation_pipeline


template <typename Precision>
symmetrix::foundation_pipeline::FoundationPipelineReadOnlyTables
MACEKokkos<Precision>::foundation_pipeline_read_only_tables() const
{
    using symmetrix::foundation_pipeline::FoundationPipelineReadOnlyTables;
    FoundationPipelineReadOnlyTables tables;
    tables.phi_offsets = foundation_pipeline_phi_offsets.data();
    tables.phi_paths = foundation_pipeline_phi_paths.data();
    tables.r1_term_offsets = foundation_pipeline_r1_term_offsets.data();
    tables.r1_term_lm1 = foundation_pipeline_r1_term_lm1.data();
    tables.r1_term_lm2 = foundation_pipeline_r1_term_lm2.data();
    tables.r1_term_path = foundation_pipeline_r1_term_path.data();
    tables.r1_term_coefficients =
        foundation_pipeline_r1_term_coefficients.data();
    tables.r0_basis_coefficients =
        foundation_pipeline_r0_basis_coefficients.data();
    tables.r1_coefficients =
        foundation_pipeline_r1_coefficients.data();
    tables.m0_weights = foundation_pipeline_m0_weights.data();
    tables.m1_weights = foundation_pipeline_m1_weights.data();
    tables.readout_m0 = foundation_pipeline_readout_m0.data();
    tables.readout_m1 = foundation_pipeline_readout_m1.data();
    tables.readout_hidden_m0 = foundation_pipeline_readout_hidden_m0.data();
    tables.readout_linear = foundation_pipeline_readout_linear.data();
    tables.readout_bias = foundation_pipeline_readout_bias.data();
    tables.readout_last = foundation_pipeline_readout_last.data();
    tables.atomic_energies = atomic_energies.data();
    return tables;
}

template <typename Precision>
const std::string& MACEKokkos<Precision>::foundation_model_file_sha256() const
{
    return model_file_sha256;
}

template <typename Precision>
std::string MACEKokkos<Precision>::foundation_native_source_sha256() const
{
#ifndef SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "unknown"
#endif
    return SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256;
}

template class MACEKokkos<float>;
template class MACEKokkos<double>;
