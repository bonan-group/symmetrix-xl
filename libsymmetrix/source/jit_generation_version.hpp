#pragma once

#include <cstdint>

namespace symmetrix::execution {

// Keep synchronized with symmetrix/generated_operator_version.py whenever
// generated code or its native consumer changes. The native stage cache
// refuses to reuse or publish an entry whose caller reports a different
// generation, so the two constants must move together.
// 20 (M7-A): the combined stage substrate ships with this branch, so every
// generated artifact and every retained operator artifact is re-rendered.
inline constexpr std::uint32_t required_jit_generation_version = 20;

}
