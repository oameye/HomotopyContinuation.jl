function step!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker
    opts = eg.options

    if state.in_endgame && state.steps_eg >= opts.max_endgame_steps
        if !isnan(state.accuracy) && state.accuracy < opts.singular_max_accuracy
            state.code = EndgameCode.SUCCESS
        elseif !check_at_infinity_at_giveup!(eg)
            state.code = EndgameCode.TERMINATED_MAX_STEPS
        end
        return nothing
    end

    if state.in_endgame
        eg_ext_steps = ext_steps(tracker.state) - state.ext_steps_eg_start
        if eg_ext_steps >= opts.max_endgame_extended_steps
            if !isnan(state.accuracy) && state.accuracy < opts.singular_max_accuracy
                state.code = EndgameCode.SUCCESS
            elseif !check_at_infinity_at_giveup!(eg)
                state.code = EndgameCode.TERMINATED_MAX_EXTENDED_STEPS
            end
            return nothing
        end
    end

    if state.in_singular_endgame
        singular_endgame_step!(eg)
        return nothing
    end

    # m = 1 paths enter the singular endgame only after a step tried to jump to zero; on
    # a backward segment s′ = 0.0 targets the endpoint.
    seg = tracker.state.segment
    is_jump_to_zero = !seg.forward && seg.s′ == 0.0

    accepted = step!(tracker)

    if tracker.state.code != TrackerCode.TRACKING
        tracking_stopped!(eg)
        return nothing
    end

    t = real(tracker.state.segment.t)

    state.jump_to_zero_attempted = (state.jump_to_zero_attempted[2], is_jump_to_zero)

    if t > opts.endgame_start
        return nothing
    end

    if !state.in_endgame
        state.in_endgame = true
        state.ext_steps_eg_start = ext_steps(tracker.state)
    end
    state.steps_eg += 1

    # Rejected steps keep the same predictor data and t-value, so the valuation is not updated.
    if !accepted
        # A valuation already certifying a singular endpoint switches to the singular
        # endgame rather than burning rejected steps near t = 0.
        if state.in_endgame && eg.val.samples >= 3 && check_finite!(eg)
            return nothing
        end
        return nothing
    end

    update!(eg.val, tracker.predictor, t)

    if !opts.only_nonsingular && eg.val.samples >= 2
        if check_finite!(eg)
            return nothing
        end
    end

    if opts.at_infinity_check && eg.val.samples >= 2
        if check_at_infinity!(eg)
            return nothing
        end
    end

    return nothing
end

function track!(
        eg::EndgameTracker,
        x₀::AbstractVector{<:Number},
        t₁::Number = 1.0,
        t₀::Number = 0.0,
        ω::Float64 = NaN,
        μ::Float64 = NaN,
        extended_precision::Bool = false,
    )::EndgameCode.T
    code = init!(
        eg, x₀, ComplexF64(t₁), ComplexF64(t₀), ω, μ, extended_precision,
    )
    if code != EndgameCode.TRACKING
        return code
    end

    while eg.state.code == EndgameCode.TRACKING
        step!(eg)
    end

    return eg.state.code
end
