# The homotopy is the instance the tracker captured, so retargeting it retargets
# the tracker.
struct AmbientWorkerState{H}
    homotopy::H
    tracker::EndgameTracker
end

# Only the homotopy `coords` names is tracked and retargeted.
struct SubspaceWorkerState
    coords::SubspaceCoords.T
    intrinsic::IntrinsicSubspaceHomotopy
    extrinsic::ExtrinsicSubspaceHomotopy
    tracker::EndgameTracker
    u::FSVec{ComplexF64}
end

# `update_weights!` mutates the `ToricHomotopy` the tracker captured.
struct PolyhedralWorkerState
    toric_homotopy::ToricHomotopy
    toric_tracker::Tracker
    coeff_tracker::EndgameTracker
    x_buffer::Vector{ComplexF64}
end
