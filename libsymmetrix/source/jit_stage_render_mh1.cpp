// MH1 pipeline stage renderers (M2 Task 3 seam; Task 4 filled the radial
// bodies, Task 5 the message bodies): dispatch, stage identity, and the
// not-yet-rendered refusal. The renderer *bodies* live in family sibling TUs —
// the `r` family in jit_stage_render_mh1_r.cpp, the `m` family in
// jit_stage_render_mh1_m.cpp — and this translation unit is the seam those
// bodies plug into, so the whole path — Python registry -> native dispatch ->
// rendered source -> fingerprint -> compile -> artifact record — has one
// closed dispatch point.
//
// Two properties are load-bearing:
//
//   - The renderable-stage table below is the single source of which MH1
//     stages can be rendered. The Python registry reads it through the
//     binding rather than restating it, so registering a renderer is a native
//     change only and no Python list can drift out of step.
//   - Every rejection names its parameter: the stage, the variant, the
//     target. A stage with no renderer is refused as such — never rendered as
//     an empty body, never silently skipped by the prepare flow.
//   - The slot's direction comes from the sequence (`mh1_stage_slot_direction`),
//     not from parsing the stage name: the family bodies re-check the name
//     against it, so a misnamed slot cannot render the wrong adjoint.
//
// Host-side code only: no Kokkos headers, no kernel arithmetic, so this TU
// links wherever jit_codegen_core.cpp links.

#include "jit_stage_render_common.hpp"

#include "jit_stage_render_mh1_c.hpp"
#include "jit_stage_render_mh1_h.hpp"
#include "jit_stage_render_mh1_readout.hpp"
#include "jit_stage_render_mh1_m.hpp"
#include "jit_stage_render_mh1_r.hpp"

#include "mh1_pipeline_sequence.hpp"

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace symmetrix::render {

namespace {

using mh1_pipeline::Mh1StageDirection;
using mh1_pipeline::Mh1StageKind;
using mh1_pipeline::Mh1StageSlot;

// Renderer bodies, per MH1 stage family. Tasks 4 and 5 landed the radial and
// message bodies, M3 Task 2 the conditioning body (jit_stage_render_mh1_c.cpp),
// M3 Task 3 the node-program body (jit_stage_render_mh1_h.cpp), and M3 Task 4
// the readout body (jit_stage_render_mh1_readout.cpp); `renderable` stays the
// single word the seam consults before it reads a contract payload.
struct Mh1StageRenderer {
    // Stage family name of the rendered body (radial / message / ...).
    std::string_view family;
    // Whether the family's body has landed. A family declared here with
    // `renderable` false is refused as "declared but not yet rendered".
    bool renderable;
};

constexpr std::array<std::pair<Mh1StageKind, Mh1StageRenderer>, 5>
    mh1_stage_renderers = {{
        {Mh1StageKind::radial,
         {"radial", true}},
        {Mh1StageKind::conditioning,
         {"conditioning", true}},
        {Mh1StageKind::message,
         {"message", true}},
        {Mh1StageKind::node_program,
         {"node_program", true}},
        {Mh1StageKind::readout,
         {"readout", true}},
    }};

const Mh1StageRenderer* mh1_stage_renderer(const Mh1StageKind kind) noexcept
{
    for (const auto& entry : mh1_stage_renderers)
        if (entry.first == kind)
            return &entry.second;
    return nullptr;
}

// The sequence slot of a requested stage, or a rejection naming the stage and
// the vocabulary it must come from. A stage name outside sequence v1 (a
// typo, an MH0 stage name, a model-wide interlude) is never rendered.
const Mh1StageSlot& mh1_render_slot(const std::string& stage)
{
    const Mh1StageSlot* slot = mh1_pipeline::mh1_pipeline_stage_slot(stage);
    if (slot == nullptr)
        reject(
            "MH1 stage '" + stage + "' is absent from sequence "
            + std::string(mh1_pipeline::mh1_pipeline_sequence_version)
            + "; renderable stages are the sequence's radial and message "
              "slots");
    return *slot;
}

} // namespace

bool mh1_stage_renderer_available(const std::string& stage)
{
    const Mh1StageSlot& slot = mh1_render_slot(stage);
    if (!slot.artifact)
        return false;
    const Mh1StageRenderer* renderer = mh1_stage_renderer(slot.kind);
    return renderer != nullptr && renderer->renderable;
}

std::vector<std::string> mh1_renderable_stages()
{
    std::vector<std::string> stages;
    for (const auto* slot : mh1_pipeline::mh1_pipeline_artifact_stages())
        if (mh1_stage_renderer_available(slot->name))
            stages.emplace_back(slot->name);
    return stages;
}

namespace {

// The pipeline's scalar spelling for an FP64 stage.
//
// The family bodies emit their arithmetic in the FP32 spelling (`using
// Scalar = float`, the `f`-suffixed math vocabulary, and the fast-math
// sigmoid's 1e38 finite bound). Those spellings are the emitted FP32 contract
// and stay byte-identical there; the FP64 route needs the same statements in
// the wider scalar, so the seam rewrites the closed vocabulary below and
// refuses, naming the token, if a future body emits a math spelling this table
// does not know. That keeps one renderer source for both precisions instead of
// a second body per family.
//
// The math spelling follows the target: a host stage includes <cmath> and
// calls the std overloads, while a device stage is compiled by NVRTC under
// __CUDACC_RTC__ (no standard library headers) and must call CUDA's
// unqualified double overloads -- `std::exp` does not exist there.
std::string mh1_double_spelling(const std::string& body, bool device)
{
    struct Replacement {
        const char* from;
        const char* to;
    };
    const Replacement replacements[] = {
        {"using Scalar = float;", "using Scalar = double;"},
        // The Host node-block tile is six rows in FP32 and three in FP64:
        // six 16-lane FP64 accumulators are three rows of two zmm registers,
        // the upstream `rows = sizeof(Precision) == 4 ? 6 : 3` register
        // budget. The column width stays 16 for both precisions.
        {"mh1_tile_rows = 6;", "mh1_tile_rows = 3;"},
        {"#define MH1_GEMM_VECTOR 1", "#define MH1_GEMM_VECTOR 0"},
        // cuBLAS phases are SGEMM-only: an FP64 artifact reports every armed
        // GEMM phase as the SIMT kind and its executor never runs.
        {"#define MH1_GEMM_CUBLAS 1", "#define MH1_GEMM_CUBLAS 0"},
        // The product tree's round-to-nearest pin exists to make the FP32
        // tree bitwise-stable against its host reference; the CUDA intrinsics
        // it names are not a double pin in this NVRTC toolchain -- an FP64
        // stage compiled with them rounds every tree product to float32. The
        // FP64 NVRTC options already pass `--fmad=false` (and the host FP64
        // path takes the plain branch), so plain multiplication/addition is
        // the IEEE round-to-nearest double arithmetic the pin intends. An
        // FP64 `layer_output` that still carries float32 resolution is what
        // makes a Richardson finite difference of the energy disagree with
        // the analytic density adjoint by ~1e-2 relative at 1e-4 steps.
        {"#define SYMMETRIX_MH1_TREE_MUL(a, b) __fmul_rn((a), (b))",
            "#define SYMMETRIX_MH1_TREE_MUL(a, b) ((a) * (b))"},
        {"#define SYMMETRIX_MH1_TREE_ADD(a, b) __fadd_rn((a), (b))",
            "#define SYMMETRIX_MH1_TREE_ADD(a, b) ((a) + (b))"},
        {"expf(", device ? "exp(" : "std::exp("},
        {"sqrtf(", device ? "sqrt(" : "std::sqrt("},
        {"tanhf(", device ? "tanh(" : "std::tanh("},
        // The FP32 fast-math guard bounded the exponent at 1e38; the FP64
        // bound is the double finite maximum, so the same saturating shape
        // holds without relying on fast-math.
        {"1.0e38f", "1.0e308"},
        // The radial reverse body reads its unit direction vectors through
        // a float cast in FP32 (the printed spelling stays byte-identical
        // there). An FP64 stage's unit vectors are the pipeline Scalar
        // (`Mh1PipelineReverseScratchT<double>::unit_xyz`), and the
        // composition always reports them unit, so the same statement must
        // read doubles. Reading them as floats is a stride/width mismatch
        // that silently produces garbage directed forces.
        //
        // Restrict the rewrite to the indexed legacy read. M4's factored
        // reverse has its own branch that explicitly selects float unit
        // vectors when `coordinate_scalar_size == sizeof(float)` and double
        // otherwise; rewriting its declaration or cast would retype that
        // FP32 branch and read a float array as doubles.
        {"static_cast<const float*>(edge_args.xyz)[coordinate_offset",
            "static_cast<const double*>(edge_args.xyz)[coordinate_offset"},
    };
    std::string rewritten = body;
    for (const auto& replacement : replacements) {
        const std::string from = replacement.from;
        const std::string to = replacement.to;
        std::size_t position = 0;
        while ((position = rewritten.find(from, position)) != std::string::npos) {
            rewritten.replace(position, from.size(), to);
            position += to.size();
        }
    }
    static constexpr const char* unhandled[] = {
        "expf(", "sqrtf(", "tanhf(", "logf(", "powf(", "fabsf(",
        "cosf(", "sinf(", "erff("};
    for (const char* token : unhandled)
        if (rewritten.find(token) != std::string::npos)
            reject(
                "MH1 float64 stage rendering does not know the emitted math "
                "spelling '" + std::string(token)
                + "'; extend the double-spelling table rather than compiling "
                  "a float-only function into an FP64 stage");
    return rewritten;
}

} // namespace

std::string mh1_stage_abi_header(
    const std::string& header, const std::string& precision)
{
    if (precision == "float32")
        return header;
    if (precision != "float64")
        reject(
            "MH1 stage precision must be float32 or float64; got '"
            + precision + "'");
    std::string widened = header;
    std::size_t replaced = 0;
    for (const char* spelling : {"const float*", "const float *"}) {
        const std::string token = spelling;
        const std::string replacement = "const void*";
        std::size_t position = 0;
        while ((position = widened.find(token, position)) != std::string::npos) {
            widened.replace(position, token.size(), replacement);
            position += replacement.size();
            ++replaced;
        }
    }
    if (replaced == 0)
        reject(
            "MH1 float64 stage ABI header declares no `const float*` arena "
            "pointer to widen; a rendered body would read doubles through the "
            "FP32 spelling");
    return widened;
}

std::string render_mh1_stage_source(
    const std::string& stage, const std::string& variant,
    const nlohmann::json& model, const std::string& target,
    const std::string& precision)
{
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    if (precision != "float32" && precision != "float64")
        reject(
            "MH1 stage precision must be float32 or float64; got '"
            + precision + "'");
    if (variant.empty())
        reject("MH1 stage '" + stage + "' requires a variant");
    const Mh1StageSlot& slot = mh1_render_slot(stage);
    if (!slot.artifact)
        reject(
            "MH1 stage '" + stage + "' is not a stage artifact: sequence "
            + std::string(mh1_pipeline::mh1_pipeline_sequence_version)
            + " executes it as the '"
            + mh1_pipeline::mh1_stage_kind_name(slot.kind)
            + "' native interlude, so it has no stage renderer");
    const Mh1StageRenderer* renderer = mh1_stage_renderer(slot.kind);
    if (renderer == nullptr)
        reject(
            "MH1 stage '" + stage + "' has no stage renderer: kind '"
            + mh1_pipeline::mh1_stage_kind_name(slot.kind)
            + "' is not an extracted stage family in this milestone");
    if (!renderer->renderable)
        reject(
            "MH1 stage '" + stage + "' is declared but not yet rendered: the "
            + std::string(renderer->family)
            + " stage renderer has not landed, and no MH1 stage artifact "
              "exists before it");
    if (variant != "baseline")
        reject(
            "MH1 " + std::string(renderer->family) + " stage '" + stage
            + "' does not support variant '" + variant
            + "'; declared variants are ['baseline']");
    const Mh1StageDirection direction =
        mh1_pipeline::mh1_stage_slot_direction(slot);
    const bool reverse = direction == Mh1StageDirection::reverse;
    std::string body;
    if (slot.kind == Mh1StageKind::radial)
        body = render_mh1_radial_stage_source(stage, reverse, model, target);
    else if (slot.kind == Mh1StageKind::conditioning)
        body = render_mh1_conditioning_stage_source(
            stage, reverse, model, target);
    else if (slot.kind == Mh1StageKind::message)
        body = render_mh1_message_stage_source(stage, reverse, model, target);
    else if (slot.kind == Mh1StageKind::node_program)
        body = render_mh1_node_program_stage_source(
            stage, reverse, model, target);
    else if (slot.kind == Mh1StageKind::readout)
        body = render_mh1_readout_stage_source(
            stage, reverse, model, target);
    else
        // Unreachable while the table above and the sequence kinds agree; kept
        // so that registering a body without wiring it here is a deliberate
        // compile-visible change rather than a silent fallthrough.
        reject(
            "MH1 stage '" + stage + "' renderer body is registered without a "
            "dispatch arm");
    return precision == "float32"
        ? body
        : mh1_double_spelling(body, is_device_target(target));
}

} // namespace symmetrix::render
