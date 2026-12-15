#pragma once

#include <string>

namespace symmetrix::foundation_pipeline {

// SHA-256 over canonical access, model, and manifest bytes.
std::string foundation_sha256_hex(const std::string& bytes);

} // namespace symmetrix::foundation_pipeline
