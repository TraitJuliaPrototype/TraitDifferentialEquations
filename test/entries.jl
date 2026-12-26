# The caller's form has the last word at every entry (traits §7): a plain function is taken as dynamic, so no inner code
# of the library is compiled for it; one given by `compiled_for` reaches the inner code, which is compiled for its type.
# Runs inside runtests.jl (which defines lorenz!, U0, P0).
module Entries
using TraitDifferentialEquations, TraitWorld
"Whether one of the functions `fs` has code compiled for a type that names `typeof(f)`."
function compiled_with(fs, f)
    T = string(typeof(f))
    return any(g -> any(m -> any(mi -> mi !== nothing && occursin(T, string(mi.specTypes)), Base.specializations(m)), methods(g)), fs)
end
end
@testset "Entries: compiled_for reaches the inner code, a plain function none of it" begin
    E, C, R, N = Entries, TraitDifferentialEquations.ODECore, TraitDifferentialEquations.TraitRodas, TraitDifferentialEquations.TraitNonlinearSolve
    ts = (0.0, 0.2)
    # each entry with the inner functions it leads to: `run(f)` with a function made by `make()`, new each time
    rhs() = (@eval (du, u, p, t) -> (du .= -u; nothing))
    res() = (@eval (r, u, p) -> (r .= u .^ 2 .- 2.0; nothing))
    jac() = (@eval (J, u, p, t) -> (J .= 0.0; for i in axes(J, 1); J[i, i] = -1.0; end; nothing))
    njac() = (@eval (J, u, p) -> (J .= 0.0; for i in axes(J, 1); J[i, i] = 2u[i]; end; nothing))
    cond() = (@eval (u, t, i) -> t > 0.1)
    econd() = (@eval (u, t, i) -> t - 0.1)
    vcond() = (@eval (out, u, t, i) -> (out[1] = t - 0.1; nothing))
    aff() = (@eval i -> nothing)
    vaff() = (@eval (i, signs) -> nothing)
    ini() = (@eval (u, t, i) -> nothing)
    loss() = (@eval p -> sum(abs2, p))
    r!(du, u, p, t) = (du .= -u; nothing)
    n!(r, u, p) = (r .= u .^ 2 .- 2.0; nothing)
    nothing!(i) = nothing
    prob(; kw...) = ODEProblem(r!, copy(U0), ts, copy(P0); kw...)
    entries = Any[
        "ODEProblem, Tsit5" => (rhs, f -> solve(ODEProblem(f, U0, ts, P0), Tsit5()), (C.tsit5_step!,)),
        "ODEProblem without parameters" => (rhs, f -> solve(ODEProblem(f, U0, ts), Tsit5()), (C.tsit5_step!,)),
        "ODEProblem at Float32" => (rhs, f -> solve(ODEProblem(f, Float32.(U0), ts, Float32.(P0)), Tsit5()), (C.tsit5_step!,)),
        "ODEProblem, Rodas5" => (rhs, f -> solve(ODEProblem(f, U0, ts, P0), Rodas5()), (R.rodas5_step!,)),
        "ODEFunction" => (rhs, f -> solve(ODEProblem(ODEFunction(f), U0, ts, P0), Tsit5()), (C.tsit5_step!,)),
        "ODEFunction's Jacobian" => (jac, f -> solve(ODEProblem(ODEFunction(r!; jac = f), U0, ts, P0), Rodas5()), (R.rodas5_step!,)),
        "init" => (rhs, f -> (i = init(ODEProblem(f, U0, ts, P0), Tsit5()); step!(i)), (C.tsit5_step!,)),
        "remake" => (rhs, f -> solve(remake(ODEProblem(f, U0, ts, P0); p = [1.0, 2.0]), Tsit5()), (C.tsit5_step!,)),
        "a discrete callback's condition" => (cond, f -> solve(prob(), Tsit5(); callback = DiscreteCallback(f, nothing!)), (C.condition, C.step_condition)),
        "a discrete callback's affect" => (aff, f -> solve(prob(), Tsit5(); callback = DiscreteCallback((u, t, i) -> t > 0.1, f)), (C.affect!, C.step_affect!)),
        "a discrete callback's initialize" => (ini, f -> solve(prob(), Tsit5(); callback = DiscreteCallback((u, t, i) -> false, nothing!; initialize = f)), (C.initialize!, C.step_initialize!)),
        "a problem's own callback" => (cond, f -> solve(prob(callback = DiscreteCallback(f, nothing!)), Tsit5()), (C.condition, C.step_condition)),
        "a continuous callback's condition" => (econd, f -> solve(prob(), Tsit5(); callback = ContinuousCallback(f, nothing!)), (C.event_condition, C.step_event_condition!)),
        "a continuous callback's affect" => (aff, f -> solve(prob(), Tsit5(); callback = ContinuousCallback((u, t, i) -> t - 0.1, f)), (C.event_affect!, C.step_event_affect!)),
        "a vector callback's condition" => (vcond, f -> solve(prob(), Tsit5(); callback = VectorContinuousCallback(f, (i, s) -> nothing, 1)), (C.vector_event_condition!, C.step_event_condition!)),
        "a vector callback's affect" => (vaff, f -> solve(prob(), Tsit5(); callback = VectorContinuousCallback((o, u, t, i) -> (o[1] = t - 0.1; nothing), f, 1)), (C.vector_event_affect!, C.step_event_affect!)),
        "gradient" => (loss, f -> gradient(f, [1.0, 2.0]), (TraitDifferentialEquations.ForwardDiff.gradient, TraitDifferentialEquations.ForwardDiff.vector_mode_gradient)),
        "NonlinearProblem" => (res, f -> solve(NonlinearProblem(f, [1.0, 1.0], [2.0]), NewtonRaphson()), (N.newton_raphson,)),
        "NonlinearFunction's Jacobian" => (njac, f -> solve(NonlinearProblem(NonlinearFunction(n!; jac = f), [1.0, 1.0], [2.0]), TrustRegion()), (N.trust_region,)),
        "SteadyStateProblem" => (rhs, f -> solve(SteadyStateProblem(f, [1.0, 1.0], [2.0]), NewtonRaphson()), (N.newton_raphson,)),
        "SteadyStateProblem of an ODE problem" => (rhs, f -> solve(SteadyStateProblem(ODEProblem(f, U0, ts, P0)), NewtonRaphson()), (N.newton_raphson,)),
    ]
    for (name, (make, run, inner)) in entries
        f, g = make(), make()
        Base.invokelatest(run, f)
        Base.invokelatest(run, compiled_for(g))
        @testset "$name" begin
            @test !E.compiled_with(inner, f)
            @test E.compiled_with(inner, g)
        end
    end
end
