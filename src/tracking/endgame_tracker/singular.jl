function add_sample!(eg::EndgameTracker, idx::Int)::Nothing
    state = eg.state
    tracker = eg.tracker
    m = state.winding_number
    t = real(tracker.state.segment.t)
    s = nthroot(t, m)
    μ_s = m > 1 ? m * s^(m - 1) : 1.0
    n = length(state.solution)

    if idx >= 3
        state.samples[1], state.samples[2], state.samples[3] =
            state.samples[2], state.samples[3], state.samples[1]
        state.sample_times[1] = state.sample_times[2]
        state.sample_times[2] = state.sample_times[3]
        state.sample_conds[1] = state.sample_conds[2]
        state.sample_conds[2] = state.sample_conds[3]
    end
    slot = min(idx + 1, 3)

    @inbounds for i in 1:n
        state.samples[slot].data[1, i] = tracker.state.x[i]
        state.samples[slot].data[2, i] = μ_s * tracker.predictor.tx3.data[2, i]
    end
    state.sample_times[slot] = s
    state.sample_conds[slot] = scaled_cond(tracker.state.jacobian.workspace, state.col_scaling)
    return nothing
end

function predict_endpoint!(eg::EndgameTracker)::Float64
    state = eg.state
    state.singular_steps >= 2 || return Inf

    if state.singular_steps == 2
        cubic_hermite!(
            state.prediction,
            state.samples[1], state.sample_times[1], 1.0,
            state.samples[2], state.sample_times[2], 1.0,
            0.0,
        )
    end

    copyto!(state.prev_prediction, state.prediction)

    cubic_hermite!(
        state.prediction,
        state.samples[2], state.sample_times[2], 1.0,
        state.samples[3], state.sample_times[3], 1.0,
        0.0,
    )

    # Accuracy estimate (MSW92 eq. 7)
    p = state.sample_times[3] / state.sample_times[2]
    diff = InfNorm()(state.prediction, state.prev_prediction)
    norm_pred = InfNorm()(state.prediction)
    acc = diff / abs(p^4 - 1.0)
    if norm_pred > 1.0e-8
        acc /= norm_pred
    end
    return acc
end

function clamp_singular_solution!(eg::EndgameTracker)::Float64
    state = eg.state
    val = eg.val
    m = state.winding_number
    n = length(state.solution)
    zero_cond = 1.0 / (m + 1)
    clamped = 0.0
    @inbounds for i in 1:n
        if val.val_x[i] >= zero_cond
            clamped = max(clamped, fast_abs(state.solution[i]))
            state.solution[i] = zero(ComplexF64)
        end
    end
    # Error of the clamped vector, bounded by the prediction error plus the
    # displacement clamping introduced. Relative, as `state.accuracy` is.
    norm_sol = InfNorm()(state.solution)
    return state.accuracy + (norm_sol > 1.0e-8 ? clamped / norm_sol : clamped)
end

# A singular estimate passes its accuracy and residual checks anywhere near a cluster of
# regular roots, so before a singular endpoint is accepted, Newton at t = 0 runs from where
# the tracker stopped. It converges quadratically only to a regular root, and Smale's
# α = βγ separates a converged regular root from rounding at a multiple one: near a root
# of multiplicity m, α ≥ (m - 1) / (2m) ≥ 1/4.
const REGULAR_ROOT_MAX_ITERS = 60
const REGULAR_ROOT_STEP = 1.0e-11
const REGULAR_ROOT_ALPHA = 0.03
# Smale's γ-theorem: Newton from every point within (3 - √7) / (2γ) of a regular root ζ
# converges quadratically to ζ, so that ball holds no other root, and a tracker's point
# inside it was heading to ζ. Outside it, Newton may have jumped to a neighbouring root
# of a cluster that another path reaches.
const GAMMA_THEOREM_RADIUS = (3 - sqrt(7)) / 2

# The start of the inverse iteration for the near-null direction has entries on the unit
# circle with phases advancing by the golden angle, which never repeat or line up with
# any structure of the system. It is fixed, so serial and parallel runs probe alike.
const GOLDEN_ANGLE = π * (3 - sqrt(5))

# What Newton from the tracker's point shows about its endpoint: a regular root whose
# γ-theorem ball holds the point, a regular root outside that ball, so the point sits in
# a cluster of regular roots it has not resolved, or nothing.
@enumx EndpointProbe begin
    REGULAR_ROOT
    CLUSTER
    INCONCLUSIVE
end

# Newton with the residual in double-double, so that rounding in a residual near a
# multiple root, where its terms cancel, cannot pass for quadratic convergence. It runs
# from the tracker's point into `eg.alpha.root`. Once a step is below `REGULAR_ROOT_STEP`
# and a sixteenth of the step before, it takes one more step and returns that step's
# size relative to the point, so that the accuracy reported for the root is the one
# Newton reaches there; Inf if Newton does not get there.
function newton_to_regular_root!(eg::EndgameTracker)::Float64
    tracker = eg.tracker
    ws = tracker.state.jacobian.workspace
    x = eg.alpha.root
    r = tracker.corrector.r
    Δx = tracker.corrector.Δx
    copyto!(x, tracker.state.x)
    previous = Inf
    converged = false
    for k in 1:REGULAR_ROOT_MAX_ITERS
        linearize!(
            tracker.corrector, tracker.homotopy, x, complex(0.0),
            tracker.state.jacobian, true,
        )
        LA.ldiv!(Δx, ws, r)
        δ = 0.0
        for i in eachindex(x, Δx)
            x[i] -= Δx[i]
            δ = max(δ, fast_abs(Δx[i]) / max(1.0, fast_abs(x[i])))
        end
        isfinite(δ) || return Inf
        converged && return δ
        converged = k >= 2 && δ <= REGULAR_ROOT_STEP && δ <= previous / 16
        previous = δ
    end
    return Inf
end

# Smale's β and γ at the root, in the 2-norm of the unscaled coordinates. β is the Newton
# step at the root, but no less than the error with which double precision locates the
# root: the step that rounding in a double-precision residual causes there, and
# eps·κ‖x‖ for the 2-norm condition number κ of the Jacobian D J with rows scaled to unit
# norm, since rounding in each equation is relative to the size of its terms, and β and
# γ do not change when an equation is scaled. Within that radius of a multiple root,
# rounding in the Jacobian makes Newton look quadratic. γ is estimated as half the
# Frobenius norm of J⁻¹ D²F(v, ·), from a finite difference of the Jacobian along the
# near-null direction v = J⁻¹D⁻¹w, which one inverse iteration finds. As ‖D J‖_F is at
# most √m and ‖w‖ = √m, ‖v‖ estimates κ.
function smale_beta_gamma!(eg::EndgameTracker)::Tuple{Float64, Float64}
    tracker = eg.tracker
    ws = tracker.state.jacobian.workspace
    H = tracker.homotopy
    B = eg.alpha
    x = B.root
    v = B.direction
    r = tracker.corrector.r
    Δx = tracker.corrector.Δx

    linearize!(tracker.corrector, H, x, complex(0.0), tracker.state.jacobian, true)
    LA.ldiv!(Δx, ws, r)
    β = LA.norm(Δx)
    evaluate!(B.rounded_residual, H, x, complex(0.0))
    for i in eachindex(r)
        B.rounded_residual[i] -= r[i]
    end
    LA.ldiv!(Δx, ws, B.rounded_residual)
    β = max(β, LA.norm(Δx))

    for i in eachindex(r)
        row² = 0.0
        for j in axes(ws.A, 2)
            row² += abs2(ws.A[i, j])
        end
        r[i] = sqrt(row²) * cis(GOLDEN_ANGLE * i)
    end
    LA.ldiv!(v, ws, r)
    norm_v = LA.norm(v)
    (isfinite(norm_v) && norm_v > 0) || return (β, Inf)
    β = max(β, eps() * norm_v * LA.norm(x))
    h = 1.0e-7 * max(1.0, LA.norm(x))
    for i in eachindex(v)
        v[i] /= norm_v
        B.shifted[i] = x[i] + h * v[i]
    end
    evaluate_and_jacobian!(r, B.shifted_jacobian, H, B.shifted, complex(0.0))

    γ² = 0.0
    for j in axes(ws.A, 2)
        for i in axes(ws.A, 1)
            r[i] = (B.shifted_jacobian[i, j] - ws.A[i, j]) / h
        end
        LA.ldiv!(Δx, ws, r)
        γ² += sum(abs2, Δx)
    end
    return (β, sqrt(γ²) / 2)
end

# On `REGULAR_ROOT` makes the root the endpoint, classified as any regular endpoint is.
# On `CLUSTER` marks the state, so that the path is tracked on to resolve its own root
# rather than end at a singular estimate. Either way the Jacobian workspace is
# overwritten.
function probe_endpoint!(eg::EndgameTracker)::EndpointProbe.T
    state = eg.state
    ensure_endgame_scaling!(state, eg.tracker)
    δ = newton_to_regular_root!(eg)
    isfinite(δ) || return EndpointProbe.INCONCLUSIVE
    β, γ = smale_beta_gamma!(eg)
    β * γ < REGULAR_ROOT_ALPHA || return EndpointProbe.INCONCLUSIVE
    root = eg.alpha.root
    x₀ = eg.tracker.state.x
    distance² = 0.0
    for i in eachindex(root, x₀)
        distance² += abs2(root[i] - x₀[i])
    end
    if !(sqrt(distance²) * γ <= GAMMA_THEOREM_RADIUS)
        state.cluster = true
        return EndpointProbe.CLUSTER
    end
    ws = eg.tracker.state.jacobian.workspace
    copyto!(state.solution, root)
    state.accuracy = δ
    state.cond = scaled_cond(ws, state.col_scaling)
    state.winding_number = 0
    state.singular = false
    classify_endpoint!(eg, ws)
    return EndpointProbe.REGULAR_ROOT
end

# Ends the path at the endpoint `state` describes, the one place a path succeeds. An
# endpoint reported as singular is probed first: it gives way to the regular root the
# probe finds, and a point of a cluster of regular roots ends nothing. Neither does an
# endpoint without a finite accuracy. Returns whether the path succeeded.
function conclude_endpoint!(eg::EndgameTracker)::Bool
    state = eg.state
    if state.singular && probe_endpoint!(eg) != EndpointProbe.REGULAR_ROOT && state.cluster
        state.singular = false
        return false
    end
    if !isfinite(state.accuracy)
        state.singular = false
        return false
    end
    state.code = EndgameCode.SUCCESS
    return true
end

function accept_singular!(eg::EndgameTracker, strict::Bool)::Bool
    state = eg.state
    opts = eg.options
    ws = eg.tracker.state.jacobian.workspace
    m = state.winding_number
    n = length(state.solution)

    state.accuracy < opts.singular_max_accuracy || return false
    verify_endpoint!(eg) == EndgameCode.SUCCESS || return false

    κ_0 = state.cond
    J0_norm = inf_norm_matrix(ws.A, unit_weight)
    κ_end = max(κ_0, inv(J0_norm))

    if strict
        κ_sample = state.sample_conds[min(state.singular_steps + 1, 3)]
        ok = (m > 1 && κ_sample > opts.min_cond && κ_end > κ_sample) ||
            (m == 1 && κ_0 > 1.0e12) ||
            (n == 1 && inv(J0_norm) < opts.min_cond)
        ok || return false
    end

    # A prediction accepted when the endgame gave up is unverified.
    if m > 1 || !strict
        state.cond = κ_end
        state.singular = true
    else
        refine_prediction!(eg)
        verify_endpoint!(eg) == EndgameCode.SUCCESS || return false
        state.cond = max(state.cond, inv(inf_norm_matrix(ws.A, unit_weight)))
        classify_endpoint!(eg, ws)
        # Newton from a winding-number-one prediction may reach a neighbouring root, so
        # a regular endpoint is left to the tracker, which finds the path's own root.
        state.singular || return false
    end
    return conclude_endpoint!(eg)
end

function predict_and_finalize!(eg::EndgameTracker)::Nothing
    state = eg.state
    opts = eg.options

    acc_clamped = clamp_singular_solution!(eg)
    if state.accuracy < opts.singular_max_accuracy
        res = verify_endpoint_residual!(eg)
        if isfinite(res) && res <= opts.max_residual
            # Latched before acceptance, which may refine `state.solution` away.
            latch_best_singular!(state, opts, acc_clamped)
            accept_singular!(eg, true) && return nothing
        end
    end
    switch_to_regular!(eg)
    return nothing
end

function give_up!(eg::EndgameTracker, failure_code::EndgameCode.T)::Nothing
    state = eg.state
    opts = eg.options
    ts = eg.tracker.state
    ws_clobbered = false

    if !state.cluster && state.in_singular_endgame && state.singular_steps >= 2
        clamp_singular_solution!(eg)
        if state.accuracy < opts.singular_max_accuracy
            accept_singular!(eg, false) && return nothing
            ws_clobbered = true
        end
    end

    if !state.cluster && state.best_singular_accuracy < opts.singular_max_accuracy
        prev_winding = state.winding_number
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        accept_singular!(eg, false) && return nothing
        state.winding_number = prev_winding
        ws_clobbered = true
    end

    # A standing at-infinity candidate is what stopped a path out of steps; without this the
    # same divergent path is at-infinity on one seed and out-of-steps on another.
    if opts.at_infinity_check && eg.val.samples >= 2
        if ws_clobbered
            ws = ts.jacobian.workspace
            evaluate_and_jacobian!(
                eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
                ts.x, ts.segment.t,
            )
            updated!(ws)
        end
        check_at_infinity!(eg, true) && return nothing
    end

    copyto!(state.solution, ts.x)
    state.accuracy = ts.accuracy
    state.cond = ts.cond_J_ẋ
    state.singular = false
    state.code = failure_code
    return nothing
end

function singular_endgame_step!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker
    opts = eg.options
    λ = opts.λ
    t_current = real(tracker.state.segment.t)
    t_new = λ * t_current

    resume_from!(tracker, complex(t_current), complex(t_new))

    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker)
        state.steps_eg += 1
        budget_code = endgame_budget_failure(eg)
        if budget_code != EndgameCode.TRACKING
            give_up!(eg, budget_code)
            return nothing
        end
    end

    if tracker.state.code != TrackerCode.SUCCESS
        give_up!(eg, tracker_code_to_endgame_code(tracker.state.code))
        return nothing
    end

    update!(eg.val, tracker.predictor, t_new)

    n = length(state.solution)
    m̂, m̂_err = estimate_winding_number(eg.val, n, opts.max_winding_number)
    if m̂_err > 0.1 || m̂ != state.winding_number
        if state.singular_steps >= 2 &&
                state.accuracy < min(opts.singular_max_accuracy, state.best_singular_accuracy)
            res = verify_endpoint_residual!(eg)
            if isfinite(res) && res <= opts.max_residual
                latch_best_singular!(state, opts, state.accuracy)
            end
        end
        switch_to_regular!(eg)
        return nothing
    end

    # Offset by 1: slot 1 holds the initial sample from switch_to_singular!
    add_sample!(eg, state.singular_steps + 1)
    state.singular_steps += 1

    if state.singular_steps < 2
        return nothing
    end

    acc = predict_endpoint!(eg)

    if state.singular_steps == 2
        # Convergence acceptance happens in predict_and_finalize!, not here.
        state.accuracy = acc
        copyto!(state.solution, state.prediction)
        return nothing
    end

    if isfinite(acc) && !(state.accuracy <= acc)
        state.accuracy = acc
        copyto!(state.solution, state.prediction)
        if state.accuracy <= 1.0e-12
            predict_and_finalize!(eg)
        end
    else
        predict_and_finalize!(eg)
    end

    return nothing
end
