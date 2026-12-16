#pragma once

// The walk workspace's Python handle (M5 Task 3): one shared workspace plus
// the read-only evaluator tables it was last bound to (the arrays are held so
// the pointers a packet carries stay valid for its lifetime).
//
// Binding-only header: the library never includes it, and it exists so the
// executor binding TU and the evaluator binding TU share the same handle type
// (the evaluator's forward composition takes the workspace through it).

#include "mh1_pipeline_workspace.hpp"

#include <pybind11/pybind11.h>

#include <memory>

namespace symmetrix::mh1_pipeline {

namespace py = pybind11;

struct Mh1PipelineWorkspaceHandle {
    // The pipeline precision this handle's workspace was sized for. One
    // handle owns exactly one of the two width-specific workspaces: the FP32
    // carrier (`workspace`) or the FP64 one (`workspace64`). The unselected
    // member stays null, so a call can never touch a workspace of the other
    // precision by accident.
    std::string precision = "float32";
    std::shared_ptr<Mh1PipelineWorkspaceT<float>> workspace;
    std::shared_ptr<Mh1PipelineWorkspaceT<double>> workspace64;
    py::object radial_basis;
    py::object atomic_energies;

    bool is_float64() const { return precision == "float64"; }

    // Visit the selected workspace (by reference and by its owning pointer,
    // for the numpy view keepalive). The caller's `fn` is instantiated once
    // per precision; only the selected arm runs.
    template <typename Fn>
    void visit(Fn&& fn) const
    {
        if (is_float64())
            fn(*workspace64, workspace64);
        else
            fn(*workspace, workspace);
    }
    template <typename Result, typename Fn>
    Result visit_as(Fn&& fn) const
    {
        if (is_float64())
            return fn(*workspace64, workspace64);
        return fn(*workspace, workspace);
    }
};

} // namespace symmetrix::mh1_pipeline
