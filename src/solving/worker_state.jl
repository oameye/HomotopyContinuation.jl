## Worker state types for thread-safe path tracking.

# ── Worker state bundles ─────────────────────────────────────────────────────

"""
    AmbientWorkerState{H}

Worker-local state for routes that track in ambient coordinates and keep the
concrete homotopy beside the tracker, so `target_parameters!` can retarget the
exact homotopy captured inside the tracker's `HomotopyEvaluator` closures.
"""
struct AmbientWorkerState{H}
    homotopy::H
    tracker::EndgameTracker
end

"""
    SubspaceWorkerState

Worker-local state for tracking from one linear subspace to another. `coords`
is `INTRINSIC` or `EXTRINSIC` and says which homotopy the tracker follows; the
other one is built around the same evaluator and is never evaluated or
retargeted. Intrinsic paths start from `u`, the start point converted into the
subspace, and their endpoints are converted back through `intrinsic`. An
extrinsic tracker on an affine chart follows `AffineChartHomotopy(extrinsic)`.
"""
struct SubspaceWorkerState
    coords::SubspaceCoords.T
    intrinsic::IntrinsicSubspaceHomotopy
    extrinsic::ExtrinsicSubspaceHomotopy
    tracker::EndgameTracker
    u::FSVec{ComplexF64}
end

"""
    PolyhedralWorkerState

Worker-local state for two-phase polyhedral homotopy tracking.
The `toric_homotopy` and `toric_tracker` are coupled — `update_weights!` must mutate
the exact `ToricHomotopy` captured inside the tracker's `HomotopyEvaluator` closures.
"""
struct PolyhedralWorkerState
    toric_homotopy::ToricHomotopy
    toric_tracker::Tracker
    coeff_tracker::EndgameTracker
    x_buffer::Vector{ComplexF64}
end
