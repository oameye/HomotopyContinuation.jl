# The concrete homotopy is kept beside the tracker so `target_parameters!` can
# retarget the exact homotopy captured inside the tracker's `HomotopyEvaluator`
# closures.
struct AmbientWorkerState{H}
    homotopy::H
    tracker::EndgameTracker
end

# `coords` says which homotopy the tracker follows; the other one is built around
# the same evaluator and is never evaluated or retargeted.
struct SubspaceWorkerState
    coords::SubspaceCoords.T
    intrinsic::IntrinsicSubspaceHomotopy
    extrinsic::ExtrinsicSubspaceHomotopy
    tracker::EndgameTracker
    u::FSVec{ComplexF64}
end

# `update_weights!` must mutate the exact `ToricHomotopy` captured inside the
# tracker's `HomotopyEvaluator` closures.
struct PolyhedralWorkerState
    toric_homotopy::ToricHomotopy
    toric_tracker::Tracker
    coeff_tracker::EndgameTracker
    x_buffer::Vector{ComplexF64}
end
