# ODECore: the trait module. A problem, callbacks and the integrator as callbacks see it are
# traits; the solvers' code is compiled for what these bounds can see (note "Keys"):
#   - a problem type that implements `rhs!` itself is the receiver type, so the solver compiles per
#     problem type;
#   - TDE's own `ODEProblem` keeps its function at parameters bounded by `Callable`: a plain function
#     as a `Dynamic{Callable{…}}`, so the solver compiles once per element and
#     parameter type, whatever the function; given as the wrapper, `compiled_for(f)`, the function's own
#     type, and the solver compiles per function;
#   - callbacks are entered at the problem's types where those are known (the problem's constructor, `solve`,
#     `init`) and stored by their trait (`Vector{Callback{U, T, P}}`, `EnteredCallbacks`); they see the integrator as a `Dynamic{IntegratorView{U, T, P}}`,
#     so a new callback compiles nothing in the solver, only its own methods at the integrator's box,
#     and a callback reads `integ.p` at the problem's parameter type;
#   - a solution is a `Trajectory{U, T}` (TraitArrayTools') and keeps its problem in the form given: code over
#     solutions is compiled per state and time type, whatever the model, and the solution's type has no
#     axis for the problem's function or type;
#   - the parameters' type stays in the outermost layer (W-63): `solve_ode` partially evaluates the
#     problem's functions on its parameters (`CoreProblem`) and adapts the callbacks (`ParamCallback`),
#     so the solvers' code is compiled per state type, whatever the parameters.
# (the body of the trait module `ODECore`, src/ODECore.jl)
using TraitWorld
using LinearAlgebra: ldiv!          # a `Solvable`'s operation (BaseTraits)
using LinearAlgebra: lu!, I, UniformScaling
using TraitIndexing                  # symbolic access (move 4): SymbolicIndexingInterface's part
using TraitArrayTools                # the solution as a trajectory (move 5): RecursiveArrayTools' part
import TraitArrayTools: times, state, at
import TraitIndexing: variable_index, parameter_index, state_values, parameter_values, current_time, system,
       series_times, series_state, series_parameters, HasSystem, getsystem   # TraitIndexing's (SymbolicIndexingInterface's part)
import LinearAlgebra
import ForwardDiff
export ODEProblemTrait, rhs!, jacobian!, rhs_function, Trajectory, Callback, condition, affect!, IntegratorView, Tsit5, ODESolution, CoreSolution, SolverOptions,
       solve_ode, ODEProblem, FunctionCallback, RHSSig, DualSig, JacSig, DUAL_CHUNK, CondSig, AffectSig, FDual, ODETag,
       no_jacobian, add_tstop!, terminate!, interp!, EventCallback, event_condition, event_affect!,
       DiscreteCallback, ContinuousCallback, FunctionEventCallback, EnteredCallbacks, enter_callbacks, enter_callbacks!,
       VectorContinuousCallback, VectorEventCallback, vector_event_length, vector_event_condition!, vector_event_affect!,
       vector_event_initialize!, FunctionVectorEventCallback, VecCondSig, VecAffectSig,
       CoreProblem, core_problem, adapt_callbacks, ODEAlgorithm, solve_core, LinearSolver, linfactor, DenseLU,
       NonlinearSolver, NLCache, nlcache, nlstage!, Newton, newton_stage!, getseries, StepView, StepCallback, StepEvent, StepCallbacks,
       enter_step_callback!, ParamIntegrator,
       ODEFunction, HasMassMatrix, mass_matrix, HasJacobianPrototype, jac_prototype, HasSystem, system, getsystem,
       HasCallbacks, problem_callbacks, takes_mass_matrix, auto_dt_reset!, save_discretes!, parameters_at,
       initialize!, event_initialize!, event_affect_neg!, no_initialize,
       CoreIntegrator, advance!, core_solution, ODEStepper, init_core, init_ode, step!, remake,
       Interpolant, interpolate, Tsit5Steps, push_step!, dense_step
# the integrator's step interface, which the solver packages implement for their integrators: public, so
# that another package's integrator may implement it (an owner-only function's methods are its owner's;
# traits §12.2, open issue 212)
public step_tstop!, step_interp!, step_dt_reset!, step_terminate!

# --- the numbers -------------------------------------------------------------------------

"""
    StateNumber

A number a state can be made of: what the solvers do with it. Beside two of its own it meets `Float64` (the step's size
and the methods' coefficients), and the result is its own or `Float64` (a `Float32` widens), so an expression is made at the
wider and stored at the state's. `primal(x)` is the value a step-size controller sees. Julia's floating-point numbers and
ForwardDiff's duals are; a package's own number is declared (`@implement ODECore.StateNumber MyFloat`).
"""
@trait StateNumber <: Interpolable begin
    Base.:-(a::StateNumber, b::Self)::Self
    Base.:+(a::StateNumber, h::Float64)::Union{Self, Float64}
    Base.:+(h::Float64, a::StateNumber)::Union{Self, Float64}
    Base.:*(a::StateNumber, h::Float64)::Union{Self, Float64}
    Base.:*(h::Float64, a::StateNumber)::Union{Self, Float64}
    Base.:/(a::StateNumber, h::Float64)::Union{Self, Float64}
    Base.zero(::Type{Self})::Self
    primal(a::StateNumber)::Float64
end
"A number that no `Float64` widens: what a dual number's parts are, so that a dual number stays its own type."
@trait WideNumber <: StateNumber begin
    Base.:+(a::WideNumber, h::Float64)::Self
    Base.:*(a::WideNumber, h::Float64)::Self
    Base.:/(a::WideNumber, h::Float64)::Self
end
"A number that carries derivatives: a `Float64` state takes the parameters' dual type, for a gradient in the parameters."
@trait DualNumber <: WideNumber begin end
# Base's numbers have these operations as `FloatLike`s too: the joint methods at a box or a wrapper known by both (traits §6.3)
for K in (Dynamic, Compiled)
    @eval Base.:-(a::$K{<:All{FloatLike, StateNumber}}, b::Float64) = unwrap(a) - b
    for X in (StateNumber, WideNumber)
        @eval Base.:+(a::$K{<:All{FloatLike, $X}}, h::Float64) = unwrap(a) + h
        @eval Base.:*(a::$K{<:All{FloatLike, $X}}, h::Float64) = unwrap(a) * h
        @eval Base.:/(a::$K{<:All{FloatLike, $X}}, h::Float64) = unwrap(a) / h
    end
    @eval Base.:+(h::Float64, a::$K{<:All{FloatLike, StateNumber}}) = h + unwrap(a)
    @eval Base.:*(h::Float64, a::$K{<:All{FloatLike, StateNumber}}) = h * unwrap(a)
end
@implement StateNumber Float16 begin; primal(x) = Float64(x); end
@implement StateNumber Float32 begin; primal(x) = Float64(x); end
@implement WideNumber Float64 begin; primal(x) = x; end
@implement WideNumber BigFloat begin; primal(x) = Float64(x); end
# (a dual number's primal value, so that gradients follow the primal's steps)
@implement DualNumber ForwardDiff.Dual{Tg,V,N} where {Tg,V <: WideNumber,N} begin; primal(x) = primal(ForwardDiff.value(x)); end

# --- the traits --------------------------------------------------------------------------

"""
What the solver needs from a problem: its initial state, time span and parameters, the right-hand
side in place at element type `T`, and its Jacobian in `u` (for implicit methods). The default
Jacobian is by finite differences of `rhs!`; a problem that can do better implements it (TDE's
`ODEProblem` does: the given Jacobian, else ForwardDiff's duals). `p` is what callbacks see as
`integ.p`.

`rhs_function(prob)` is the user's right-hand side partially evaluated on the parameters, `(du, u, t)`,
as a plain value (W-63), for a solver that enters it at a signature of its own choosing (Rodas5 at the duals of a chunk picked from the
state's length, at its `init`); `nothing` (the default) when the problem has no such function or
brings its own Jacobian, and the solver calls `jacobian!`.
"""
@trait ODEProblemTrait{T <: StateNumber, P} begin
    @const u0::Vector{T}
    @const tspan::Tuple{Float64, Float64}
    @const p::P
    rhs!(prob::ODEProblemTrait{T, P}, du::Vector{T}, u::Vector{T}, t::Float64)::Nothing
    jacobian!(prob::ODEProblemTrait{T, P}, J::Matrix{T}, u::Vector{T}, t::Float64)::Nothing = fd_jacobian!(prob, J, u, t)
    rhs_function(prob::ODEProblemTrait{T, P})::Any = nothing
end

"The default Jacobian: forward differences of `rhs!` (an internal function: `prob` is a trait object, a problem itself, or the core's `CoreProblem`)."
function fd_jacobian!(prob, J::Matrix{T}, u::Vector{T}, t::Float64) where {T <: StateNumber}
    n = length(u)
    f0 = zeros(T, n); f1 = zeros(T, n); up = copy(u)
    _rhs!(prob, f0, u, t)
    for j in 1:n
        h = sqrt(eps(Float64)) * max(abs(primal(u[j])), 1.0)
        up[j] = u[j] + h
        _rhs!(prob, f1, up, t)
        for i in 1:n
            J[i, j] = (f1[i] - f0[i]) / h
        end
        up[j] = u[j]
    end
    return nothing
end

"""
    IntegratorView{U, T, P}

What a callback sees of the integrator: the state `u::U` (its contents writable), the time `t::T`,
the last step's size `dt::T`, the parameters `p::P` (by name: `ps[:σ]`, a `ParameterView{P}`), the problem's system
(`HasSystem`: `getsystem(integ)`, SciML's `integ.f.sys`), its values and names (`ValueProvider{U, P}`,
`IndexProvider{Symbol}`: `getu(integ, idx)(integ)`, `getstate(integ, :x)`), two flags, and three operations: `add_tstop!`
(a time the solver must step to), `terminate!`, and `interp!(i, out, τ)`, the state at `τ` within
the last accepted step by the solver's interpolant; `auto_dt_reset!`, the next step's size estimated again
from the state (after a callback changed the state or the parameters), and `save_discretes!`, the
parameters saved at the current time into the solution (after a callback changed them: SciML's
`save_discretes!`; `parameters_at(sol, τ)` reads them back). `U`, `T` and `P` are defined by the fields, so
a callback reads `integ.p` at the problem's parameter type. The outer layer's `ParamIntegrator` conforms;
it is also what `init` returns.
"""
@trait IntegratorView{U, T, P} <: (HasProperty{:ps, ParameterView{P}}, HasSystem, ValueProvider{U, P}, IndexProvider{Symbol}) begin
    @const u::U
    @const t::T
    @const dt::T
    @const p::P
    u_modified::Bool
    terminated::Bool
    add_tstop!(i::IntegratorView{U, T, P}, τ::T)::Nothing
    terminate!(i::IntegratorView{U, T, P})::Nothing
    interp!(i::IntegratorView{U, T, P}, out::U, τ::T)::Nothing
    auto_dt_reset!(i::IntegratorView{U, T, P})::Nothing
    save_discretes!(i::IntegratorView{U, T, P})::Nothing
end

"""
    Callback{U, T, P}

A discrete callback, checked after every accepted step: `condition` decides, `affect!` acts on the
integrator, which it sees as a `Dynamic{IntegratorView{U, T, P}}`; `initialize!` runs once at the solver's
`init`, at the initial state (SciML's `initialize`: for example, times to stop at). The integrator keeps its
callbacks as `Vector{Callback{U, T, P}}`, so their types reach neither the integrator's type nor the driver.
A callback type implements it at the problem's types: `@implement Callback{Vector{Float64}, Float64, P} MyCallback`.
"""
@trait Callback{U, T, P} begin
    condition(cb::Callback{U, T, P}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Bool
    affect!(cb::Callback{U, T, P}, integ::Dynamic{IntegratorView{U, T, P}})::Nothing
    initialize!(cb::Callback{U, T, P}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Nothing = nothing
end

"""
    EventCallback{U, T, P}

A continuous callback: an event where the scalar `event_condition` changes sign within a step; the
solver locates it by bisection on the interpolant (`interp!`), moves the integrator to it, and calls
`event_affect!` where the condition rises through zero (from negative), `event_affect_neg!` where it
falls (SciML's `affect!` and `affect_neg!`; by default the same). Every crossing is an event.
`event_initialize!` runs once at the solver's `init`.
"""
@trait EventCallback{U, T, P} begin
    event_condition(cb::EventCallback{U, T, P}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Float64
    event_affect!(cb::EventCallback{U, T, P}, integ::Dynamic{IntegratorView{U, T, P}})::Nothing
    event_affect_neg!(cb::EventCallback{U, T, P}, integ::Dynamic{IntegratorView{U, T, P}})::Nothing = event_affect!(cb, integ)
    event_initialize!(cb::EventCallback{U, T, P}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Nothing = nothing
end

"""
    VectorEventCallback{U, T, P}

A continuous callback of several conditions (SciML's `VectorContinuousCallback`): `vector_event_condition!` writes
its `vector_event_length` conditions into `out`, once per point whatever their number; an event where one changes
sign within a step, located per condition; the solver moves the integrator to the earliest and calls
`vector_event_affect!`, told which conditions crossed there: `signs[j]` is `1` where condition `j` rose through zero,
`-1` where it fell, `0` elsewhere. `vector_event_initialize!` runs once at the solver's `init`.
"""
@trait VectorEventCallback{U, T, P} begin
    vector_event_length(cb::VectorEventCallback{U, T, P})::Int
    vector_event_condition!(cb::VectorEventCallback{U, T, P}, out::Vector{Float64}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Nothing
    vector_event_affect!(cb::VectorEventCallback{U, T, P}, integ::Dynamic{IntegratorView{U, T, P}}, signs::Vector{Int8})::Nothing
    vector_event_initialize!(cb::VectorEventCallback{U, T, P}, u::U, t::T, integ::Dynamic{IntegratorView{U, T, P}})::Nothing = nothing
end

"""
    EnteredCallbacks{U, T, P}

The user's callbacks entered at a problem's types `(U, T, P)`: the discrete ones in a `Vector{Callback{U, T, P}}`,
the continuous ones in a `Vector{EventCallback{U, T, P}}`, those of several conditions in a
`Vector{VectorEventCallback{U, T, P}}`. Storage typed by the traits (traits reference §8.1): each
callback is kept in the form it was given, and code over the record is fully typed (§14). Made by `enter_callbacks`
where the problem's types are known: `ODEProblem` keeps its callbacks so, `solve` and `init` enter theirs.
"""
struct EnteredCallbacks{U,T,P}
    discrete::Vector{Callback{U,T,P}}
    continuous::Vector{EventCallback{U,T,P}}
    vector::Vector{VectorEventCallback{U,T,P}}
end
EnteredCallbacks{U,T,P}() where {U,T,P} = EnteredCallbacks{U,T,P}(Callback{U,T,P}[], EventCallback{U,T,P}[], VectorEventCallback{U,T,P}[])
Base.isempty(e::EnteredCallbacks) = isempty(e.discrete) && isempty(e.continuous) && isempty(e.vector)

"""
    StepView{U, T}

The integrator as the solver core's callbacks see it: `IntegratorView` without the parameters, so
that the core's code is compiled per state type, whatever the parameters (W-63). The outer layer's
`ParamIntegrator` gives the user's callbacks an `IntegratorView{U, T, P}` over it.
"""
@trait StepView{U, T} begin
    @const u::U
    @const t::T
    @const dt::T
    u_modified::Bool
    terminated::Bool
    step_tstop!(i::StepView{U, T}, τ::T)::Nothing
    step_terminate!(i::StepView{U, T})::Nothing
    step_interp!(i::StepView{U, T}, out::U, τ::T)::Nothing
    step_dt_reset!(i::StepView{U, T})::Nothing
end

"A discrete callback as the solver core calls it: over `StepView{U, T}`, without the parameters."
@trait StepCallback{U, T} begin
    step_condition(cb::StepCallback{U, T}, u::U, t::T, sv::Dynamic{StepView{U, T}})::Bool
    step_affect!(cb::StepCallback{U, T}, sv::Dynamic{StepView{U, T}})::Nothing
    step_initialize!(cb::StepCallback{U, T}, u::U, t::T, sv::Dynamic{StepView{U, T}})::Nothing = nothing
end

"""
A continuous callback as the solver core calls it: `step_event_length` conditions, written into `out` (of that length)
by `step_event_condition!`; an event where one changes sign; `step_event_affect!` told the crossings' signs, one per
condition (`1` rising, `-1` falling, `0` none). A callback of one condition is a vector of one.
"""
@trait StepEvent{U, T} begin
    step_event_length(cb::StepEvent{U, T})::Int
    step_event_condition!(cb::StepEvent{U, T}, out::Vector{Float64}, u::U, t::T, sv::Dynamic{StepView{U, T}})::Nothing
    step_event_affect!(cb::StepEvent{U, T}, sv::Dynamic{StepView{U, T}}, signs::Vector{Int8})::Nothing
    step_event_initialize!(cb::StepEvent{U, T}, u::U, t::T, sv::Dynamic{StepView{U, T}})::Nothing = nothing
end

"""
    StepCallbacks{U, T}

The callbacks of a solve as the solver core takes them: the discrete ones in a `Vector{StepCallback{U, T}}`, the
continuous ones in a `Vector{StepEvent{U, T}}`. Storage typed by the traits (traits reference §8.1): each callback
is kept in the form it was given, and code over the record is fully typed (§14). `enter_step_callback!` adds a
callback by its trait; a value of both traits is a continuous one.
"""
struct StepCallbacks{U,T}
    discrete::Vector{StepCallback{U,T}}
    continuous::Vector{StepEvent{U,T}}
end
StepCallbacks{U,T}() where {U,T} = StepCallbacks{U,T}(StepCallback{U,T}[], StepEvent{U,T}[])
Base.isempty(cs::StepCallbacks) = isempty(cs.discrete) && isempty(cs.continuous)
"Add a value of `StepCallback{U, T}` or `StepEvent{U, T}` to the core's callbacks, by its trait (traits reference §5.5)."
enter_step_callback!(cs::StepCallbacks{U,T}, cb::StepEvent{U,T}) where {U,T} = (push!(cs.continuous, cb); cs)
enter_step_callback!(cs::StepCallbacks{U,T}, cb::StepCallback{U,T}) where {U,T} = (push!(cs.discrete, cb); cs)
enter_step_callback!(cs::StepCallbacks{U,T}, cb::All{StepEvent{U,T}, StepCallback{U,T}}) where {U,T} = (push!(cs.continuous, cb); cs)

"""
The continuous callbacks' state in a solver, per callback: its conditions at the last accepted point (`prev`; `NaN`
just after its own event), scratch for its conditions (`cur`, `nudge`, `bis`) and the signs its affect is told.
"""
struct EventState
    prev::Vector{Vector{Float64}}
    cur::Vector{Vector{Float64}}
    nudge::Vector{Vector{Float64}}
    bis::Vector{Vector{Float64}}
    signs::Vector{Vector{Int8}}
end
function EventState(events::Vector{StepEvent{U,T}}) where {U,T}
    n = Int[step_event_length(e) for e in events]
    z() = [zeros(k) for k in n]
    return EventState(z(), z(), z(), z(), [zeros(Int8, k) for k in n])
end

"""
    Interpolant{U, T}

A solver's dense output (open issue 117): the state at any time `τ` within the steps it took, by the solver's
own interpolant. An open set, as the solvers are: each solver keeps its steps in a record of its own that
implements this trait (`Tsit5Steps` for Tsit5, TraitRodas' `Rodas5Steps`), and the solution keeps it as a
field typed by the trait, so its type has no axis for the solver. `τ` is within the steps (the solution checks).
"""
@trait Interpolant{U, T} begin
    interpolate(ip::Interpolant{U, T}, τ::T)::U
end

"""
What a solver returns (the core's solution, W-63): the saved times and states, the return code, the
counts, and the solver's interpolant (`interp`: kept, or `nothing` when the solve kept no dense output). It has
no problem: the core never sees the parameters. `solve_ode` makes the user's `ODESolution` from it.
"""
struct CoreSolution{T}
    t::Vector{Float64}
    u::Vector{Vector{T}}
    retcode::Symbol
    naccept::Int
    nreject::Int
    nf::Int
    interp::Union{Nothing,Interpolant{Vector{T},Float64}}
end
"A solution without dense output."
CoreSolution{T}(t::Vector{Float64}, u::Vector{Vector{T}}, retcode::Symbol, naccept::Int, nreject::Int, nf::Int) where {T} = CoreSolution{T}(t, u, retcode, naccept, nreject, nf, nothing)

"""
The step of a dense output that holds `τ`: the first whose end is at or after `τ` (so at an event's time the step
that ends there, whose state is the one saved before the event's affect); `ends` are the steps' ends, in order.
"""
dense_step(ends::Vector{Float64}, τ::Float64) = min(searchsortedfirst(ends, τ), length(ends))

"""
    Tsit5Steps{T}

Tsit5's dense output: per accepted step its start `t0`, its end `t1` (an event's time where an event cut it), its
size `dt`, the state at its start and its seven stages `k`; the state between by Tsit5's own interpolant
(`tsit5_interp!`), as its `saveat` and event location take it.
"""
struct Tsit5Steps{T <: StateNumber}
    t0::Vector{Float64}
    t1::Vector{Float64}
    dt::Vector{Float64}
    u0::Vector{Vector{T}}
    k::Vector{NTuple{7,Vector{T}}}
end
Tsit5Steps{T}() where {T} = Tsit5Steps{T}(Float64[], Float64[], Float64[], Vector{T}[], NTuple{7,Vector{T}}[])
"Keep an accepted step."
function push_step!(d::Tsit5Steps{T}, t0::Float64, t1::Float64, dt::Float64, u0::Vector{T}, k::NTuple{7,Vector{T}}) where {T}
    push!(d.t0, t0); push!(d.t1, t1); push!(d.dt, dt)
    push!(d.u0, copy(u0)); push!(d.k, map(copy, k))
    return nothing
end
"""
    CoreIntegrator{U, T}

A solver's integrator as the outer layer drives it (SciML's `init`, `step!`, `solve!`): `advance!` takes one
accepted step, with its events, saves and callbacks, and returns `false` when it cannot step (at the end of
the span, terminated, or a failure); `core_solution` is what it saved so far, with the return code. The same
value is the callbacks' `StepView{U, T}`. Made by a steppable algorithm's `init_core` (`ODEStepper`).
"""
@trait CoreIntegrator{U, T} <: StepView{U, T} begin
    advance!(i::CoreIntegrator{U, T})::Bool
    core_solution(i::CoreIntegrator{U, T})::CoreSolution
end

# --- optional properties of a problem's function, and of a problem (open issue 119) -------------

"""
    HasMassMatrix

A value with a mass matrix `M` (SciML's `f.mass_matrix`): the problem `M du/dt = f(u, p, t)`. Implemented by
a problem's function type (a callable model, `ODEFunction`) or a problem type. The front end reads it at the
problem's construction (`ODEProblem`), and `solve` and `init` refuse a mass matrix other than the identity
for an algorithm that does not take one (`takes_mass_matrix`).
"""
@trait HasMassMatrix begin
    mass_matrix(x::HasMassMatrix)::Any
end

"""
    HasJacobianPrototype

A value with a Jacobian's sparsity prototype (SciML's `f.jac_prototype`), or `nothing`. A hint: the problem
keeps it for the solvers that use one; a solver that does not computes the dense Jacobian, with the same
results.
"""
@trait HasJacobianPrototype begin
    jac_prototype(x::HasJacobianPrototype)::Any
end

"""
    HasCallbacks

A problem that keeps callbacks (SciML's `ODEProblem(…; callback)`), in any form `enter_callbacks` takes (`nothing`,
one, a tuple, a vector, callbacks entered already): `solve` and `init` enter them at the problem's types, before the
ones they are given. TDE's `ODEProblem` keeps them entered (`EnteredCallbacks`).
"""
@trait HasCallbacks begin
    problem_callbacks(x::HasCallbacks)::Any
end


# The front end's reads of a function's or a problem's optional properties: the trait's, or the default. By
# dispatch, so that code which knows the value's type knows the answer: TDE's own records (`ODEProblem`,
# `ODEFunction`) by their fields, a member of the property's trait by its operation, anything else the default.
"The system object `x` carries, or `nothing`."
_system(@nospecialize(x)) = nothing
_system(x::HasSystem) = system(x)
"""
The mass matrix `x` carries (`HasMassMatrix`), or the identity. A callable object (not a function: a closure's
captured variables are its fields) or a problem with a `mass_matrix` property other than the identity that does
not declare the trait (SciML's convention reads the property) is refused: solving it as an ODE would ignore the
mass matrix.
"""
_mass_matrix(x::HasMassMatrix) = mass_matrix(x)
function _mass_matrix(x)
    x isa Function && return I
    _check_undeclared(Undeclared(x))
    return I
end
"A value whose type declares nothing, held at no type (mutable: nothing knows its field's), so that it is read by reflection."
mutable struct Undeclared
    x::Any
end
_check_undeclared(u::Undeclared) =
    hasfield(typeof(u.x), :mass_matrix) && !_is_identity(getfield(u.x, :mass_matrix)) && _undeclared_mass_matrix(u.x)
Base.@nospecializeinfer @noinline _undeclared_mass_matrix(@nospecialize(x)) = throw(ArgumentError(string(
    "a value of type ", nameof(typeof(x)), " has a property `mass_matrix` other than the identity but does not ",
    "implement `HasMassMatrix`: declare it (`@implement HasMassMatrix …`), so that the solvers see it")))
"Whether a mass matrix is the identity: then the problem is an ODE."
_is_identity(@nospecialize(M))::Bool = (M isa UniformScaling || M isa AbstractMatrix) && (M == I) === true
"The Jacobian prototype `x` carries (`HasJacobianPrototype`), or `nothing`."
_jac_prototype(@nospecialize(x)) = nothing
_jac_prototype(x::HasJacobianPrototype) = jac_prototype(x)
"The callbacks a problem keeps (`HasCallbacks`), or none."
_problem_callbacks(@nospecialize(x)) = nothing
_problem_callbacks(x::HasCallbacks) = problem_callbacks(x)
"A system's names, where it provides them (`IndexProvider{Symbol}`), kept `Dynamic`; else `nothing`."
# (a system of another index type, `IndexProvider{I}`, open issue 118, has no names: its indices serve `getu`)
_names(@nospecialize(s)) = s isa IndexProvider{Symbol} ? Dynamic{IndexProvider{Symbol}}(s) : nothing

# --- the signatures of plain functions --------------------------------------------------------

"The signature of a plain right-hand side `f(du, u, p, t)`, at element type `T` (`Float64`, or dual numbers for gradients through `solve`)."
const RHSSig{P,T} = Tuple{Vector{T},Vector{T},P,Float64}
"The signature of a plain Jacobian `jac(J, u, p, t)` (SciML's `ODEFunction(f; jac)`), at element type `T`."
const JacSig{P,T} = Tuple{Matrix{T},Vector{T},P,Float64}
"The signature of a plain callback condition `condition(u, t, integ)`, at the problem's types."
const CondSig{U,T,P} = Tuple{U,T,Dynamic{IntegratorView{U,T,P}}}
"The signature of a plain `affect!(integ)`."
const AffectSig{U,T,P} = Tuple{Dynamic{IntegratorView{U,T,P}}}
"A vector continuous callback's condition, `condition(out, u, t, integ)`, and its affect, `affect!(integ, signs)`."
const VecCondSig{U,T,P} = Tuple{Vector{Float64},U,T,Dynamic{IntegratorView{U,T,P}}}
const VecAffectSig{U,T,P} = Tuple{Dynamic{IntegratorView{U,T,P}},Vector{Int8}}

# --- ForwardDiff's dual numbers, tagged by the library ----------------------------------------
# (wrapping by facts: the trait module calls ForwardDiff directly; session 23 used its own duals)

"The library's tag for ForwardDiff's duals: they are the library's, whatever the model function."
struct ODETag end
"ForwardDiff's dual number with the library's tag and chunk size `N`."
const FDual{N} = ForwardDiff.Dual{ODETag,Float64,N}

"The signature of a plain right-hand side at the library's duals."
const DualSig{P,N} = Tuple{Vector{FDual{N}},Vector{FDual{N}},P,Float64}

"The chunk of the Jacobian's dual numbers: fixed, so that it is no part of a problem's type (a last chunk may be partial)."
const DUAL_CHUNK = 8

# --- the solver core: the functions partially evaluated on the parameters (W-63) ------------------

"The right-hand side as the solver core calls it, partially evaluated on the parameters: `f(du, u, t)`, at element type `T`."
const CoreRHSSig{T} = Tuple{Vector{T},Vector{T},Float64}
"The Jacobian as the solver core calls it: `jac(J, u, t)`."
const CoreJacSig{T} = Tuple{Matrix{T},Vector{T},Float64}
"The right-hand side at the library's duals of chunk `N`, as the solver core calls it."
const CoreDualSig{N} = Tuple{Vector{FDual{N}},Vector{FDual{N}},Float64}

"""
    PartialFn(f, p)

A function of `(a, u, p, t)` partially evaluated on the parameters: `(a, u, t) -> f(a, u, p, t)`. The
parameters' type stays in this record, which the solver core keeps at a signature without it. The user's function is called
for its effect: what it returns is dropped here, in whichever form the solver keeps the record.
"""
struct PartialFn{F,P}
    f::F
    p::P
end
(r::PartialFn)(a, u, t) = (r.f(a, u, r.p, t); nothing)
@implement Callable PartialFn{F,P} where {F,P}          # a callable type that is no `Function` (traits §9)
"""
    in_form(X, k, f)

`f`, which the library makes of the value `k` its caller gave it, in the form the caller chose: compiled for its own type
where `k` came by `compiled_for`, else dynamic at the trait `X` (as `default_dynamic` takes `k` itself).
"""
in_form(::Type{X}, k, f) where {X} = Dynamic{X}(f)
in_form(::Type{X}, k::Compiled, f) where {X} = Compiled(f)
"A problem type's own `rhs!`, partially evaluated on the problem (a problem that implements `ODEProblemTrait` itself)."
struct ProblemRHS{M}
    m::M
end
(r::ProblemRHS)(du, u, t) = rhs!(r.m, du, u, t)
@implement Callable ProblemRHS{M} where {M}          # a callable type that is no `Function` (traits §9)
"A problem type's own `jacobian!` (its default: finite differences of its `rhs!`), partially evaluated on the problem."
struct ProblemJac{M}
    m::M
end
(r::ProblemJac)(J, u, t) = jacobian!(r.m, J, u, t)
@implement Callable ProblemJac{M} where {M}          # a callable type that is no `Function` (traits §9)
"No Jacobian given at the core: by the duals, else by finite differences (never called)."
core_no_jacobian(J, u, t) = nothing
const CoreNoJacobian = typeof(core_no_jacobian)

"""
    ODEProblem{T, P, F, D, J}

TDE's own problem, the canonical implementation of `ODEProblemTrait`: a plain right-hand side
`f(du, u, p, t)`, an initial state, a time span, parameters, and optionally a Jacobian
`jac(J, u, p, t)` (SciML's split: the user's functions come in a plain record, `ODEFunction`, which
has no parameter for `u`'s or `p`'s type; the problem has them). The problem keeps each function
partially evaluated on its parameters (`PartialFn(f, p)`, W-63), at a parameter bounded by `Callable`
at a signature without the parameters, in the form the function was given (W-151): the wrapper,
`Compiled(PartialFn(f, p))`, under `compiled_for(f)`, so the solver compiles per function; a box,
`Dynamic{Callable{…}}`, otherwise, so the solver compiles once per state type,
whatever the function and the parameters:
- `f::F` at `CoreRHSSig{T}`;
- `ad`: whether the Jacobian is by dual numbers (a `Float64` state, no Jacobian given): then `f` is seen
  at the library's duals where the Jacobian needs it (traits reference §5.8, §6.5);
- `jac::J` at `CoreJacSig{T}`, the given Jacobian; without one, the library's `core_no_jacobian`,
  kept compiled, so `jacobian!` folds on `J`.
A solver that picks its own dual chunk sees the function at its duals by boxing the box's function again
at that signature (`rhs_function`; traits reference §7.7).
`p` is what callbacks see as `integ.p`, the same object the kept functions hold. The optional properties
its function carried (open issue 119), each read at the front end and kept as given: the system object
(`HasSystem`) with its names where it provides them, the mass matrix (`HasMassMatrix`), the Jacobian
prototype (`HasJacobianPrototype`); and the callbacks it keeps (`HasCallbacks`), entered at its types. Made by the front end
`ODEProblem(f, u0, tspan, p; callback)`.
"""
struct ODEProblem{T <: StateNumber,P,F<:Callable{CoreRHSSig{T},Nothing},J<:Callable{CoreJacSig{T},Nothing}}
    f::F
    u0::Vector{T}
    tspan::Tuple{Float64,Float64}
    p::P
    jac::J
    ad::Bool
    sys::Any                                       # the system object, or nothing
    names::Union{Nothing,Dynamic{IndexProvider{Symbol}}}   # its names (move 4), where it provides them
    mass_matrix::Any                               # the identity, or the function's
    mass_identity::Bool                            # whether it is the identity: then the problem is an ODE
    jac_prototype::Any                             # nothing, or the function's
    callbacks::EnteredCallbacks{Vector{T},Float64,P}   # the callbacks it keeps, entered at its types
end
"No Jacobian given (the four-argument form, for a user's `ODEFunction`; never called)."
no_jacobian(J, u, p, t) = nothing
rhs!(prob::ODEProblem{T}, du::Vector{T}, u::Vector{T}, t::Float64) where {T} = (prob.f(du, u, t)::Nothing; nothing)
"The Jacobian: the given one; else by ForwardDiff's duals for a `Float64` state, by finite differences otherwise."
# unbounded on purpose (traits §7.3): it calls the function at the library's duals, a second signature it is kept at (§9)
@unbounded jacobian!(prob::ODEProblem{T,P,F,J}, Jm::Matrix{T}, u::Vector{T}, t::Float64) where {T,P,F,J} =
    J === CoreNoJacobian ? _own_jacobian!(prob, Jm, u, t) :
    (prob.jac(Jm, u, t)::Nothing; nothing)
"""
The user's function partially evaluated, for a solver that picks its own dual chunk: the function the box holds
(`unwrap`, traits reference §7.4); `nothing` where the function is compiled or a Jacobian was given.
"""
rhs_function(prob::ODEProblem{T,P,F,J}) where {T,P,F,J} = F <: Dynamic && J === CoreNoJacobian ? unwrap(prob.f) : nothing
# ForwardDiff declares nothing: what the Jacobian by duals takes from it, two assumptions (`assumptions(ODECore)` lists them, the tests ask them)
_dual(x::Float64, ps::NTuple{N,Float64}) where {N} = @assume FDual{N}(x, ForwardDiff.Partials(ps))::FDual{N}
_partial(d::FDual{N}, k::Int) where {N} = @assume ForwardDiff.partials(d, k)::Float64
"""
The Jacobian by duals: one call of the right-hand side, seen at the library's duals of chunk `N`, per chunk of `N`
columns. Its declared result reaches the callers compiled by facts, where the entry sees a function kept at
another signature at `Any` (move 5: the problem kept by its solution is checked as a member of its family).
"""
function _ad_jacobian!(fd::Callable{CoreDualSig{N},Nothing}, J::Matrix{Float64}, u::Vector{Float64}, t::Float64, ::Val{N})::Nothing where {N}
    n = length(u)
    ud = Vector{FDual{N}}(undef, n)
    dd = Vector{FDual{N}}(undef, n)
    for c0 in 1:N:n
        for j in 1:n
            ud[j] = _dual(u[j], ntuple(k -> j == c0 + k - 1 ? 1.0 : 0.0, Val(N)))
        end
        fd(dd, ud, t)::Nothing
        for k in 1:N
            col = c0 + k - 1
            col > n && break
            for i in 1:n
                J[i, col] = _partial(dd[i], k)
            end
        end
    end
    return nothing
end
@implement ODEProblemTrait{T,P} ODEProblem{T,P,F,J} where {T,P,F,J}
@implement HasSystem ODEProblem{T,P,F,J} where {T,P,F,J} begin
    system(x) = getfield(x, :sys)
end
@implement HasMassMatrix ODEProblem{T,P,F,J} where {T,P,F,J} begin
    mass_matrix(x) = getfield(x, :mass_matrix)
end
@implement HasJacobianPrototype ODEProblem{T,P,F,J} where {T,P,F,J} begin
    jac_prototype(x) = getfield(x, :jac_prototype)
end
@implement HasCallbacks ODEProblem{T,P,F,J} where {T,P,F,J} begin
    problem_callbacks(x) = getfield(x, :callbacks)
end

"""
    CoreProblem{T, F, D, J}

The problem as the solver core sees it (W-63): the initial state, the time span, and the functions
partially evaluated on the parameters, each kept at a parameter bounded by `Callable` at a signature
without them (traits reference §7.4):
- `f::F` at `CoreRHSSig{T}`;
- `ad`: whether the Jacobian is by duals, `f` seen there;
- `jac::J` at `CoreJacSig{T}` (`core_no_jacobian`: by the duals, else by finite differences);
Its type names no parameter type, so the solvers' code is compiled per state type. Made by
`core_problem`, the outer layer.
"""
struct CoreProblem{T <: StateNumber,F<:Callable{CoreRHSSig{T},Nothing},J<:Callable{CoreJacSig{T},Nothing}}
    f::F
    u0::Vector{T}
    tspan::Tuple{Float64,Float64}
    jac::J
    ad::Bool
end
core_rhs!(m::CoreProblem{T}, du::Vector{T}, u::Vector{T}, t::Float64) where {T} = (m.f(du, u, t)::Nothing; nothing)
"The Jacobian of a problem that was given none: by the duals at a `Float64` state whose function is seen there, else by finite differences."
@unbounded _own_jacobian!(m, Jm::Matrix{Float64}, u::Vector{Float64}, t::Float64) =
    m.ad ? _ad_jacobian!(m.f::Callable{CoreDualSig{DUAL_CHUNK},Nothing}, Jm, u, t, Val(DUAL_CHUNK)) : fd_jacobian!(m, Jm, u, t)
_own_jacobian!(m, Jm::Matrix{T}, u::Vector{T}, t::Float64) where {T <: StateNumber} = fd_jacobian!(m, Jm, u, t)
"The core's Jacobian: the given one; else by the duals for a `Float64` state; else by finite differences."
# unbounded on purpose, as `jacobian!`: the function at the duals
@unbounded core_jacobian!(m::CoreProblem{T,F,J}, Jm::Matrix{T}, u::Vector{T}, t::Float64) where {T,F,J} =
    J === CoreNoJacobian ? _own_jacobian!(m, Jm, u, t) :
    (m.jac(Jm, u, t)::Nothing; nothing)
"The problem's right-hand side, whatever the problem: its `rhs!`, or the core's partially evaluated function."
_rhs!(prob, du, u, t) = rhs!(prob, du, u, t)
_rhs!(m::CoreProblem, du, u, t) = core_rhs!(m, du, u, t)
"""
    core_problem(prob) -> CoreProblem

The outer layer's step (W-63): the problem's functions partially evaluated on its parameters. TDE's
`ODEProblem` keeps them so already (`PartialFn`): they pass in the form they are kept, a box or a wrapper
(traits reference §7.4, §8). For a problem type that implements `ODEProblemTrait` itself, its
`rhs!` and `jacobian!` partially evaluated on the problem, dynamic unless the problem came by `compiled_for`.
"""
function core_problem(prob::ODEProblem{T,P,F,J}) where {T,P,F,J}
    # a compiled function: the problem type is a member of the problem family, checked at its first use (traits §4.7)
    F <: Dynamic || _member_checked(prob)
    return CoreProblem{T,F,J}(prob.f, prob.u0, prob.tspan, prob.jac, prob.ad)
end
"Nothing: the bound's first-use check of the problem type, as a member of the problem family."
_member_checked(prob::ODEProblemTrait) = nothing
# the problem's own `rhs!` and `jacobian!`, dynamic at the core's signatures (traits §7.7), so the core's type names neither
# the problem's type nor its parameters; compiled for it where its caller asked for that. Open on purpose (traits §7.3): it stores the problem in
# records whose parameter takes its type
@unbounded core_problem(prob::ODEProblemTrait{T,P}) where {T,P} =
    CoreProblem(in_form(Callable{CoreRHSSig{T},Nothing}, prob, ProblemRHS(prob)), prob.u0, prob.tspan,
                in_form(Callable{CoreJacSig{T},Nothing}, prob, ProblemJac(prob)), false)

"""
    DiscreteCallback(condition, affect!; initialize = no_initialize)
    ContinuousCallback(condition, affect!, affect_neg! = affect!; initialize = no_initialize)

The user's callback from plain functions (SciML's): `condition(u, t, integ)::Bool` (discrete) or
`::Float64` (continuous: an event where it changes sign), `affect!(integ)`; for a continuous callback
`affect_neg!(integ)` where the condition falls through zero (`affect!` where it rises); `initialize(u, t, integ)`,
called once at the solver's `init` (SciML's `initialize`, without the callback argument). They keep the functions
before the problem's types are known, as given (a field typed by `Callable`; open issue 159);
a solver's `init` enters them at `(U, T, P)` (`enter_callbacks`). Every crossing is an event: an affect
of `nothing` (SciML's "not an event in this direction") is refused. The solution saves the state before and
after each affect (SciML's `save_positions` at its default; `save_step!`, `save_state!`).
"""
struct DiscreteCallback
    condition::Callable              # a function kept without a signature (open issue 159)
    affect!::Callable
    initialize::Callable
    @unbounded DiscreteCallback(c::Callable, a::Union{Nothing,Callable}; initialize::Callable = no_initialize) = new(c, _affect(a), initialize)
end
struct ContinuousCallback
    condition::Callable
    affect!::Callable
    affect_neg!::Callable
    initialize::Callable
    @unbounded ContinuousCallback(c::Callable, a::Union{Nothing,Callable}, an::Union{Nothing,Callable} = a; initialize::Callable = no_initialize) =
        new(c, _affect(a), _affect(an), initialize)
end
"""
    VectorContinuousCallback(condition, affect!, len; initialize = no_initialize)

A continuous callback of `len` conditions from plain functions (SciML's): `condition(out, u, t, integ)` writes them
into `out`, a `Vector{Float64}` of length `len`; `affect!(integ, signs)` at the earliest crossing, `signs` a
`Vector{Int8}` (`1`: condition `j` rose through zero there, `-1`: it fell, `0`: neither). Entered at the problem's types
as `ContinuousCallback` is (`FunctionVectorEventCallback`).
"""
struct VectorContinuousCallback
    condition::Callable
    affect!::Callable
    len::Int
    initialize::Callable
    # (the count bounded by Base's `IntegerLike`, traits §10.1: `Int(len)` is its operation, so the count is an `Int`
    # for every member, W-192 FT-T2; an `Integer` is an open abstract type, whose `Int` a type under it may not have)
    @unbounded function VectorContinuousCallback(c::Callable, a::Union{Nothing,Callable}, len::IntegerLike; initialize::Callable = no_initialize)
        n = Int(len)
        return n >= 1 ? new(c, _affect(a), n, initialize) : throw(ArgumentError("VectorContinuousCallback: len is at least 1"))
    end
end
"A callback's `initialize` that does nothing (the default)."
no_initialize(u, t, integ) = nothing
@unbounded _affect(a::Callable) = a
_affect(::Nothing) =
    throw(ArgumentError("an affect of `nothing` is not taken: every crossing is an event (pass a function that does nothing)"))

"""
A discrete callback as the integrator keeps it: its functions at the problem's types, each in the form it was given
(open issue 159): a plain function boxed at its signature where it is entered (`_enter_callback!`), so
one type serves every callback of plain functions; a function given as `compiled_for(f)` kept as the wrapper, so its
calls are compiled for it.
"""
struct FunctionCallback{U,T,P,C<:Callable{CondSig{U,T,P},Bool},A<:Callable{AffectSig{U,T,P},Nothing},I<:Callable{CondSig{U,T,P},Nothing}}
    cond::C
    aff::A
    init::I
end
FunctionCallback{U,T,P}(c::Callable{CondSig{U,T,P},Bool}, a::Callable{AffectSig{U,T,P},Nothing},
                                 i::Callable{CondSig{U,T,P},Nothing}) where {U,T,P} =
    FunctionCallback{U,T,P,typeof(c),typeof(a),typeof(i)}(c, a, i)
condition(cb::FunctionCallback{U,T,P}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = cb.cond(u, t, integ)
affect!(cb::FunctionCallback{U,T,P}, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = (cb.aff(integ); nothing)
initialize!(cb::FunctionCallback{U,T,P}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = (cb.init(u, t, integ); nothing)
@implement Callback{U,T,P} FunctionCallback{U,T,P,C,A,I} where {U,T,P,C,A,I}

"A continuous callback as the integrator keeps it, its functions in the forms they were given."
struct FunctionEventCallback{U,T,P,C<:Callable{CondSig{U,T,P},Float64},A<:Callable{AffectSig{U,T,P},Nothing},
                             N<:Callable{AffectSig{U,T,P},Nothing},I<:Callable{CondSig{U,T,P},Nothing}}
    cond::C
    aff::A
    affneg::N
    init::I
end
FunctionEventCallback{U,T,P}(c::Callable{CondSig{U,T,P},Float64}, a::Callable{AffectSig{U,T,P},Nothing},
                                      an::Callable{AffectSig{U,T,P},Nothing}, i::Callable{CondSig{U,T,P},Nothing}) where {U,T,P} =
    FunctionEventCallback{U,T,P,typeof(c),typeof(a),typeof(an),typeof(i)}(c, a, an, i)
event_condition(cb::FunctionEventCallback{U,T,P}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = cb.cond(u, t, integ)
event_affect!(cb::FunctionEventCallback{U,T,P}, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = (cb.aff(integ); nothing)
event_affect_neg!(cb::FunctionEventCallback{U,T,P}, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = (cb.affneg(integ); nothing)
event_initialize!(cb::FunctionEventCallback{U,T,P}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} = (cb.init(u, t, integ); nothing)
@implement EventCallback{U,T,P} FunctionEventCallback{U,T,P,C,A,N,I} where {U,T,P,C,A,N,I}

"A vector continuous callback as the integrator keeps it, its functions in the forms they were given."
struct FunctionVectorEventCallback{U,T,P,C<:Callable{VecCondSig{U,T,P},Nothing},A<:Callable{VecAffectSig{U,T,P},Nothing},
                                   I<:Callable{CondSig{U,T,P},Nothing}}
    cond::C
    aff::A
    len::Int
    init::I
end
FunctionVectorEventCallback{U,T,P}(c::Callable{VecCondSig{U,T,P},Nothing}, a::Callable{VecAffectSig{U,T,P},Nothing}, len::Int,
                                   i::Callable{CondSig{U,T,P},Nothing}) where {U,T,P} =
    FunctionVectorEventCallback{U,T,P,typeof(c),typeof(a),typeof(i)}(c, a, len, i)
vector_event_length(cb::FunctionVectorEventCallback) = cb.len
vector_event_condition!(cb::FunctionVectorEventCallback{U,T,P}, out::Vector{Float64}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} =
    (cb.cond(out, u, t, integ); nothing)
vector_event_affect!(cb::FunctionVectorEventCallback{U,T,P}, integ::Dynamic{IntegratorView{U,T,P}}, signs::Vector{Int8}) where {U,T,P} =
    (cb.aff(integ, signs); nothing)
vector_event_initialize!(cb::FunctionVectorEventCallback{U,T,P}, u::U, t::T, integ::Dynamic{IntegratorView{U,T,P}}) where {U,T,P} =
    (cb.init(u, t, integ); nothing)
@implement VectorEventCallback{U,T,P} FunctionVectorEventCallback{U,T,P,C,A,I} where {U,T,P,C,A,I}

"""
    enter_callbacks(cbs, U, P) -> EnteredCallbacks{U, Float64, P}
    enter_callbacks!(e, cbs) -> e

The user's callbacks entered at a problem's types `(U, Float64, P)`, where those types are known (`ODEProblem`'s
constructor, `solve`, `init`). `cbs` is `nothing`, one callback, a tuple, a vector, or callbacks entered already.
A `DiscreteCallback` or `ContinuousCallback` becomes a record of its functions at the signatures, each in the form
it was given (`FunctionCallback`, `FunctionEventCallback`); a value of a callback type is stored as it is, refused
if it does not conform at these types. Where the caller's code knows the callbacks' types (none, one, a tuple, a
vector of one type) the entry is fully typed (traits reference §14): a tuple is entered item by item at each item's
type. A `Vector{Any}` is the caller's own: each item is dispatched when it runs. Callbacks entered at other types
are entered again from the functions they keep (`remake` at new parameters).
"""
function enter_callbacks(cbs, ::Type{U}, ::Type{P}) where {U,P}
    e = EnteredCallbacks{U,Float64,P}()
    enter_callbacks!(e, cbs)
    return e
end
enter_callbacks!(e::EnteredCallbacks, ::Nothing) = e
enter_callbacks!(e::EnteredCallbacks, cbs::Tuple) = (_enter_each!(e, cbs...); e)
enter_callbacks!(e::EnteredCallbacks, cbs::AbstractVector) = (for cb in cbs; _enter_callback!(e, cb); end; e)
enter_callbacks!(e::EnteredCallbacks{U,T,P}, cbs::EnteredCallbacks{U,T,P}) where {U,T,P} =
    (append!(e.discrete, cbs.discrete); append!(e.continuous, cbs.continuous); append!(e.vector, cbs.vector); e)
function enter_callbacks!(e::EnteredCallbacks, cbs::EnteredCallbacks)
    for cb in cbs.discrete; _enter_callback!(e, cb); end
    for cb in cbs.continuous; _enter_callback!(e, cb); end
    for cb in cbs.vector; _enter_callback!(e, cb); end
    return e
end
enter_callbacks!(e::EnteredCallbacks, cb) = (_enter_callback!(e, cb); e)
_enter_each!(e::EnteredCallbacks) = nothing
_enter_each!(e::EnteredCallbacks, cb, cbs...) = (_enter_callback!(e, cb); _enter_each!(e, cbs...))
# SciML's records: their functions, kept without a signature, taken at the problem's, each dynamic unless it came by
# `compiled_for`
_at_effect(::Type{S}, f::Callable) where {S} = default_dynamic(Callable{S,Nothing}, f)
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::DiscreteCallback) where {U,T,P} =
    (push!(e.discrete, FunctionCallback{U,T,P}(default_dynamic(Callable{CondSig{U,T,P},Bool}, cb.condition),
                                               _at_effect(AffectSig{U,T,P}, cb.affect!), _at_effect(CondSig{U,T,P}, cb.initialize))); nothing)
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::ContinuousCallback) where {U,T,P} =
    (push!(e.continuous, FunctionEventCallback{U,T,P}(default_dynamic(Callable{CondSig{U,T,P},Float64}, cb.condition),
                                                      _at_effect(AffectSig{U,T,P}, cb.affect!), _at_effect(AffectSig{U,T,P}, cb.affect_neg!),
                                                      _at_effect(CondSig{U,T,P}, cb.initialize))); nothing)
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::VectorContinuousCallback) where {U,T,P} =
    (push!(e.vector, FunctionVectorEventCallback{U,T,P}(_at_effect(VecCondSig{U,T,P}, cb.condition), _at_effect(VecAffectSig{U,T,P}, cb.affect!),
                                                        cb.len, _at_effect(CondSig{U,T,P}, cb.initialize))); nothing)
# SciML's records entered at other types: entered again from the functions they keep (a box's function; a
# wrapper as it is), at the new types; at their own types, kept
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::FunctionCallback{U,T,P}) where {U,T,P} = (push!(e.discrete, cb); nothing)
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::FunctionEventCallback{U,T,P}) where {U,T,P} = (push!(e.continuous, cb); nothing)
_enter_callback!(e::EnteredCallbacks{U,T,P}, cb::FunctionVectorEventCallback{U,T,P}) where {U,T,P} = (push!(e.vector, cb); nothing)
_enter_callback!(e::EnteredCallbacks, cb::FunctionCallback) =
    _enter_callback!(e, DiscreteCallback(_given(cb.cond), _given(cb.aff); initialize = _given(cb.init)))
_enter_callback!(e::EnteredCallbacks, cb::FunctionEventCallback) =
    _enter_callback!(e, ContinuousCallback(_given(cb.cond), _given(cb.aff), _given(cb.affneg); initialize = _given(cb.init)))
_enter_callback!(e::EnteredCallbacks, cb::FunctionVectorEventCallback) =
    _enter_callback!(e, VectorContinuousCallback(_given(cb.cond), _given(cb.aff), cb.len; initialize = _given(cb.init)))
# a callback of a type of its own, by its trait: it goes to the vector of that trait, which takes a plain member, a box and a wrapper
# alike. A value of `VectorEventCallback` is one of several conditions, whatever else it implements, and one of `EventCallback` a
# continuous one; any other value is no callback here (the error's hint names the traits it is no member of)
@unbounded _enter_callback!(e::EnteredCallbacks, cb) = _enter_member!(e, cb)
function _enter_member!(e::EnteredCallbacks{U,T,P}, cb)::Nothing where {U,T,P}
    cb isa VectorEventCallback{U,T,P} && return _keep!(e.vector, cb)
    cb isa EventCallback{U,T,P} && return _keep!(e.continuous, cb)
    cb isa Callback{U,T,P} && return _keep!(e.discrete, cb)
    throw(MethodError(_keep!, (e.discrete, cb)))
end
_keep!(cs::Vector{VectorEventCallback{U,T,P}}, cb::VectorEventCallback{U,T,P}) where {U,T,P} = (push!(cs, cb); nothing)
_keep!(cs::Vector{EventCallback{U,T,P}}, cb::EventCallback{U,T,P}) where {U,T,P} = (push!(cs, cb); nothing)
_keep!(cs::Vector{Callback{U,T,P}}, cb::Callback{U,T,P}) where {U,T,P} = (push!(cs, cb); nothing)
"A function as it was given to a callback: a box's object (the box was made at the old signature), else the value."
_given(k::Callable)::Callable = k isa Dynamic ? unwrap(k)::Callable : k

"""
    ParamIntegrator{U, T, P}

The integrator as the user sees it (`IntegratorView{U, T, P}`): what callbacks see, and what `init` returns.
Over the solver core's `StepView{U, T}` (W-63): the core's state (the same array), copies of its time, step
and flags, and the parameters. The adapters copy the time, step and flags in before each of the user's
functions and the flags back after it (a declared field is a stored field, traits reference §3.3); the
operations go to the core's view. One per solve, shared by its callbacks. It also keeps:
- the problem's system object and names (`HasSystem`, move 4);
- the parameters saved by `save_discretes!` (times `pt`, values `pu`; the problem's at the start), for the solution;
- for `init`, the solver's integrator (`core`, a `Dynamic{CoreIntegrator{U, T}}`, so its type has no axis for the
  algorithm) and the problem as given, for `solve!`'s solution.
"""
mutable struct ParamIntegrator{U,T,P}
    u::U
    t::T
    dt::T
    const p::P
    u_modified::Bool
    terminated::Bool
    sv::Union{Nothing,Dynamic{StepView{U,T}}}
    const sys::Any                                       # the problem's system object, or nothing
    const names::Union{Nothing,Dynamic{IndexProvider{Symbol}}}   # its names (move 4), or none
    const pt::Vector{Float64}                            # the parameters saved: times
    const pu::Vector{P}                                  # and values
    core::Union{Nothing,Dynamic{CoreIntegrator{U,T}}}   # the solver's integrator (`init`), or nothing (`solve`)
    prob::Any                                            # the problem as given (`init`), or nothing
end
add_tstop!(i::ParamIntegrator{U,T}, τ::T) where {U,T} = (step_tstop!(i.sv::Dynamic{StepView{U,T}}, τ); nothing)
terminate!(i::ParamIntegrator) = (i.terminated = true; nothing)
interp!(i::ParamIntegrator{U,T}, out::U, τ::T) where {U,T} = (step_interp!(i.sv::Dynamic{StepView{U,T}}, out, τ); nothing)
auto_dt_reset!(i::ParamIntegrator{U,T}) where {U,T} = (step_dt_reset!(i.sv::Dynamic{StepView{U,T}}); nothing)
# (a copy of the parameters is saved: the solve goes on changing the integrator's)
save_discretes!(i::ParamIntegrator{U,T}) where {U,T <: Floatable} = (push!(i.pt, Float64(i.t)); push!(i.pu, deepcopy(i.p)); nothing)
# `integ.ps`, the parameters by name: a property of the integrator's own (`HasProperty{:ps, …}`, traits §10.1)
Base.getproperty(i::ParamIntegrator, s::Symbol) = s === :ps ? ParameterView(getfield(i, :p), getfield(i, :names)) : getfield(i, s)
@implement HasProperty{:ps, ParameterView{P}} ParamIntegrator{U,T,P} where {U,T,P}
@implement IntegratorView{U,T,P} ParamIntegrator{U,T,P} where {U,T <: Floatable,P}
# the integrator a callback sees, by name: `getstate(integ, :x)`, `getparam(integ, :σ)` (SciML's `integ[:x]`,
# `integ.ps[:σ]`), through the traits the integrator conforms to (traits §6.5)
@implement IndexProvider{Symbol} ParamIntegrator{U,T,P} where {U,T,P} begin
    variable_index(i, sym) = (sys = getfield(i, :names); sys === nothing ? nothing : variable_index(sys, sym))
    parameter_index(i, sym) = (sys = getfield(i, :names); sys === nothing ? nothing : parameter_index(sys, sym))
end
@implement ValueProvider{U,P} ParamIntegrator{U,T,P} where {U,T <: Floatable,P} begin
    state_values(i) = getfield(i, :u)
    parameter_values(i) = getfield(i, :p)
    current_time(i) = Float64(getfield(i, :t))
end
@implement HasSystem ParamIntegrator{U,T,P} where {U,T,P} begin
    system(i) = getfield(i, :sys)
end

function _sync_in!(pi::ParamIntegrator{U,T}, sv::StepView{U,T}) where {U,T}
    pi.sv = Dynamic{StepView{U,T}}(sv)        # the field's type: wrapped (a `Dynamic` stays itself)
    pi.u = sv.u; pi.t = sv.t; pi.dt = sv.dt
    pi.u_modified = sv.u_modified; pi.terminated = sv.terminated
    return nothing
end
_sync_out!(pi::ParamIntegrator{U,T}, sv::StepView{U,T}) where {U,T} =
    (sv.u_modified = pi.u_modified; sv.terminated = pi.terminated; nothing)

"A user's discrete callback, kept at the problem's types, adapted to the solver core (W-63): the outer layer's, compiled per parameter type."
struct ParamCallback{U,T,P}
    cb::Callback{U,T,P}
    pi::ParamIntegrator{U,T,P}
    view::Dynamic{IntegratorView{U,T,P}}
end
step_condition(c::ParamCallback{U,T}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); condition(c.cb, u, t, c.view))
step_affect!(c::ParamCallback{U,T}, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); affect!(c.cb, c.view); _sync_out!(c.pi, sv); nothing)
step_initialize!(c::ParamCallback{U,T}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); initialize!(c.cb, u, t, c.view); _sync_out!(c.pi, sv); nothing)
@implement StepCallback{U,T} ParamCallback{U,T,P} where {U,T,P}

"A user's continuous callback, adapted to the solver core."
struct ParamEvent{U,T,P}
    cb::EventCallback{U,T,P}
    pi::ParamIntegrator{U,T,P}
    view::Dynamic{IntegratorView{U,T,P}}
end
step_event_length(c::ParamEvent) = 1
step_event_condition!(c::ParamEvent{U,T}, out::Vector{Float64}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); out[1] = event_condition(c.cb, u, t, c.view); nothing)
step_event_affect!(c::ParamEvent{U,T}, sv::Dynamic{StepView{U,T}}, signs::Vector{Int8}) where {U,T} =
    (_sync_in!(c.pi, sv); signs[1] > 0 ? event_affect!(c.cb, c.view) : event_affect_neg!(c.cb, c.view); _sync_out!(c.pi, sv); nothing)
step_event_initialize!(c::ParamEvent{U,T}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); event_initialize!(c.cb, u, t, c.view); _sync_out!(c.pi, sv); nothing)
@implement StepEvent{U,T} ParamEvent{U,T,P} where {U,T,P}

"A user's continuous callback of several conditions, adapted to the solver core."
struct ParamVectorEvent{U,T,P}
    cb::VectorEventCallback{U,T,P}
    pi::ParamIntegrator{U,T,P}
    view::Dynamic{IntegratorView{U,T,P}}
end
step_event_length(c::ParamVectorEvent) = vector_event_length(c.cb)
step_event_condition!(c::ParamVectorEvent{U,T}, out::Vector{Float64}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); vector_event_condition!(c.cb, out, u, t, c.view); nothing)
step_event_affect!(c::ParamVectorEvent{U,T}, sv::Dynamic{StepView{U,T}}, signs::Vector{Int8}) where {U,T} =
    (_sync_in!(c.pi, sv); vector_event_affect!(c.cb, c.view, signs); _sync_out!(c.pi, sv); nothing)
step_event_initialize!(c::ParamVectorEvent{U,T}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T} =
    (_sync_in!(c.pi, sv); vector_event_initialize!(c.cb, u, t, c.view); _sync_out!(c.pi, sv); nothing)
@implement StepEvent{U,T} ParamVectorEvent{U,T,P} where {U,T,P}

"The outer layer's integrator at a problem's initial state (each view of the solver's replaces it): its parameters (saved at `t0` when callbacks may change them), system and names."
function param_integrator(u0::U, p::P, t0::Float64, sys, names, save::Bool) where {U,P}
    pi = ParamIntegrator{U,Float64,P}(u0, t0, 0.0, p, false, false, nothing, sys, names, Float64[], P[], nothing, nothing)
    save && save_discretes!(pi)
    return pi
end

"""
    adapt_callbacks(cbs, Vector{T}, p) -> StepCallbacks{Vector{T}, Float64}
    adapt_callbacks!(pi, cbs) -> StepCallbacks{U, Float64}

The outer layer's step for callbacks (W-63): the user's callbacks, entered at the problem's types
`(U, Float64, P)` (`enter_callbacks`), each adapted to the solver core, which sees them as
`StepCallback{U, Float64}` and `StepEvent{U, Float64}`, without the parameters. They share the integrator `pi`.
"""
adapt_callbacks(cbs, ::Type{Vector{T}}, p::P) where {T,P} =
    adapt_callbacks!(param_integrator(T[], p, 0.0, nothing, nothing, false), enter_callbacks(cbs, Vector{T}, P))
function adapt_callbacks!(pi::ParamIntegrator{U,T,P}, cbs::EnteredCallbacks{U,T,P}) where {U,T,P}
    view = Dynamic{IntegratorView{U,T,P}}(pi)
    out = StepCallbacks{U,T}()
    # each adapter's type is its constructor's: the constructor's call at a value known by its trait is left to dispatch,
    # so its result is asserted, and the push is compiled here (an image keeps another package's code, Base's `push!`,
    # where its own code calls it; open issue 228)
    for k in cbs.discrete; push!(out.discrete, ParamCallback{U,T,P}(k, pi, view)::ParamCallback{U,T,P}); end
    for k in cbs.continuous; push!(out.continuous, ParamEvent{U,T,P}(k, pi, view)::ParamEvent{U,T,P}); end
    for k in cbs.vector; push!(out.continuous, ParamVectorEvent{U,T,P}(k, pi, view)::ParamVectorEvent{U,T,P}); end
    return out
end

"The callbacks' `initialize` at a solver's `init`, at the initial state (SciML's `initialize_callbacks!`): the continuous ones, then the discrete ones."
function initialize_step_callbacks!(d::Vector{StepCallback{U,T}}, c::Vector{StepEvent{U,T}}, u::U, t::T, sv::Dynamic{StepView{U,T}}) where {U,T}
    for cb in c; step_event_initialize!(cb, u, t, sv); end
    for cb in d; step_initialize!(cb, u, t, sv); end
    return nothing
end

# --- options, solution, the integrator ---------------------------------------------------------

struct Tsit5 end

struct SolverOptions
    abstol::Float64
    reltol::Float64
    dtmax::Float64
    maxiters::Int
    saveat::Vector{Float64}          # empty: save every step
    tstops::Vector{Float64}          # times the solver must step to (SciML's `tstops`)
    dense::Bool                      # keep the solver's interpolant (SciML's `dense`; default: without `saveat`)
end
SolverOptions(abstol::Float64, reltol::Float64, dtmax::Float64, maxiters::Int, saveat::Vector{Float64}) = SolverOptions(abstol, reltol, dtmax, maxiters, saveat, Float64[])
SolverOptions(abstol::Float64, reltol::Float64, dtmax::Float64, maxiters::Int, saveat::Vector{Float64}, tstops::Vector{Float64}) = SolverOptions(abstol, reltol, dtmax, maxiters, saveat, tstops, isempty(saveat))
"The front end's defaults (`solve`'s keywords)."
const DEFAULT_OPTIONS = SolverOptions(1e-6, 1e-3, Inf, 100_000, Float64[], Float64[])

"""
    ODESolution{T, P}

A solution as the user sees it (SciML's move 5): the saved times `t` and states `u`, the return code, the
counts, and the problem it solves, kept in the form given (`sol.prob`, a field typed `ODEProblemTrait{T, P}`). Its
type names the state's element type and the parameters' type, never the model, the function or the solver: one
solution type for every function, model, problem type and solver of those types. A
`Trajectory{Vector{T}, Float64}`; `sol(τ)` is `at(sol, τ)`: by the solver's interpolant where the solve kept
one (`interp`, a field typed `Interpolant{Vector{T}, Float64}`: with `dense`, the default without `saveat`; open
issue 117), else linear between the saved states.
"""
struct ODESolution{T <: StateNumber,P}
    t::Vector{Float64}
    u::Vector{Vector{T}}
    retcode::Symbol
    naccept::Int
    nreject::Int
    nf::Int
    prob::ODEProblemTrait{T,P}                  # the problem, kept: no axis for its function or its type
    sys::Any                                     # the problem's system object, or nothing
    names::Union{Nothing,Dynamic{IndexProvider{Symbol}}} # its names, or none
    pt::Vector{Float64}                          # the parameters saved by callbacks (`save_discretes!`): times,
    pu::Vector{P}                                # and values; empty when no callback could change them
    interp::Union{Nothing,Interpolant{Vector{T},Float64}}   # the solver's dense output, or none
end

# the solution as a trajectory (move 5): `Trajectory` is TraitArrayTools', RecursiveArrayTools' stand-in,
# so code over trajectories needs no solver
@implement Trajectory{Vector{T},Float64} ODESolution{T,P} where {T,P} begin
    times(s) = getfield(s, :t)
    state(s, k) = getfield(s, :u)[k]
    # asserted: a call at the field's abstract type is a run-time site, whose result is `Any` under facts (open issue 157)
    at(s, τ) = dense_at(getfield(s, :interp), getfield(s, :t), getfield(s, :u), τ)::Vector{T}
end
"The state at `τ`: by the solver's interpolant, or linear between the saved states without one; `DomainError` outside the saved times."
function dense_at(ip, ts::Vector{Float64}, us::Vector{Vector{E}}, τ::Float64) where {E <: StateNumber}
    ip === nothing && return linear_at(ts, us, τ)
    (isempty(ts) || τ < ts[1] || τ > ts[end]) &&
        throw(DomainError(τ, "outside the saved times $(isempty(ts) ? "(none)" : (ts[1], ts[end]))"))
    return interpolate(ip, τ)::Vector{E}   # asserted: a run-time site's result is `Any` under facts (open issue 157)
end
"""
    sol(τ; idxs = nothing)
    sol(τ, idx)
    sol(τs::AbstractVector; idxs = nothing)

The solution at the time `τ::Float64` (`at`; the core's API takes time at `Float64`, a plain layer converts other
reals: W-192 FT-T2), or the values `idxs` select there (SciML's `sol(t; idxs)`): a state's index (`Int`), a
name (`Symbol`, through the problem's names), a vector of them, or an index of the system's own type
(`IndexProvider{I}`, open issue 118: a state variable, a parameter or an observed value, read by `getu` at the
state at `τ` and the parameters in force there). At several times: a `DiffEqArray` of the states without `idxs`,
else the vector of the values.
"""
(s::ODESolution)(τ::Float64; idxs = nothing) = idxs === nothing ? at(s, τ) : s(τ, idxs)
(s::ODESolution)(τs::AbstractVector{Float64}; idxs = nothing) =
    idxs === nothing ? DiffEqArray([at(s, τ) for τ in τs], τs) : _values_at(s, τs, idxs)
(s::ODESolution)(τ::Float64, i::Int) = at(s, τ)[i]
function (s::ODESolution)(τ::Float64, sym::Symbol)
    i = variable_index(s, sym)
    i === nothing && throw(ArgumentError("no state variable named :$sym"))
    return at(s, τ)[i]
end
(s::ODESolution)(τ::Float64, idxs::AbstractVector) = _plain(idxs) ? [s(τ, i) for i in idxs] : _value_at(getu(s, idxs), s, τ)
(s::ODESolution)(τ::Float64, idx) = _value_at(getu(s, idx), s, τ)
"Whether `idxs` are positions and names only (read without the system's getters)."
_plain(idx) = idx isa Union{Int,Symbol} || (idx isa AbstractVector && all(i -> i isa Union{Int,Symbol}, idx))
"The value a getter reads at `τ`: at the state there and the parameters in force there."
_value_at(g::Getter, s::ODESolution, τ::Float64) = g(at(s, τ), parameters_at(s, τ), τ)
_values_at(s::ODESolution, τs, idx) = _plain(idx) ? [s(τ, idx) for τ in τs] :
    (g = getu(s, idx); [_value_at(g, s, τ) for τ in τs])   # one getter for every time

# --- symbolic access (move 4, E-160): the solution's names are its problem's ---------------------------------
# the operations on the kept names themselves
@implement IndexProvider{Symbol} ODESolution{T,P} where {T,P} begin
    variable_index(s, sym) = (sys = getfield(s, :names); sys === nothing ? nothing : variable_index(sys, sym))
    parameter_index(s, sym) = (sys = getfield(s, :names); sys === nothing ? nothing : parameter_index(sys, sym))
end
@implement HasSystem ODESolution{T,P} where {T,P} begin
    system(s) = getfield(s, :sys)
end
"""
    parameters_at(sol, τ)

The parameters in force at `τ`: the last values saved at or before `τ` (`save_discretes!` in a callback; the
problem's at the start), or the problem's parameters where no callback could change them.
"""
function parameters_at(s::ODESolution{T,P}, τ::Float64) where {T,P}
    pt = getfield(s, :pt)
    isempty(pt) && return getfield(s, :prob).p
    k = searchsortedlast(pt, τ)
    return getfield(s, :pu)[max(k, 1)]
end
# a solution's values: its final state, and its problem's parameters
@implement ValueProvider{Vector{T},P} ODESolution{T,P} where {T,P} begin
    state_values(s) = last(getfield(s, :u))
    parameter_values(s) = getfield(s, :prob).p
    current_time(s) = last(getfield(s, :t))
end
# a solution's values at its saved times, with the parameters in force at each (`getu(sol, idx)(sol)`, open issue 118)
@implement SeriesProvider{Vector{T},P} ODESolution{T,P} where {T,P} begin
    series_times(s) = getfield(s, :t)
    series_state(s, k) = getfield(s, :u)[k]
    series_parameters(s, k) = parameters_at(s, getfield(s, :t)[k])
end
"The time series of state variable `sym` (SciML's `sol[:x]`): one getter per element type, whatever the names' provider."
function getseries(s::All{Trajectory{U,Float64}, IndexProvider{Symbol}}, sym::Symbol)::Vector{T} where {T, U <: Indexable{T}}
    i = variable_index(s, sym)
    i === nothing && throw(ArgumentError("no state variable named :$sym"))
    ts = times(s)
    return T[state(s, k)[i] for k in eachindex(ts)]
end
"`sol.ps[:σ]`: the solution's parameters by name."
struct ParamView{T <: StateNumber,P}
    s::ODESolution{T,P}
end
Base.getindex(v::ParamView, sym::Symbol) = getparam(v.s, sym)
# the sugar, by the owner of the type (move 4: for scripts; trait code reads `getseries`, `getparam`)
Base.getindex(s::ODESolution, sym::Symbol) = getseries(s, sym)
Base.getproperty(s::ODESolution, name::Symbol) = name === :ps ? ParamView(s) : getfield(s, name)
"""
    sol[i, :]
    sol[i, k]
    sol[:, k]

State variable `i` at every saved time (a vector, beside `sol.t`: `lines(sol.t, sol[i, :])`), at the `k`-th of them,
and the state there. `length(sol)` is the number of saved times.
"""
Base.getindex(s::ODESolution, i::Int, ::Colon) = component(s, i)
Base.getindex(s::ODESolution, i::Int, k::Int) = getfield(s, :u)[k][i]
Base.getindex(s::ODESolution, ::Colon, k::Int) = copy(getfield(s, :u)[k])
Base.length(s::ODESolution) = length(getfield(s, :t))

# --- printing: what one wants to see at the prompt, a few lines. The bodies take the parts whose types name no
# model, so they are compiled per element type, in this package's image (its workload shows one of each)
_span_text(ts::Vector{Float64}) = isempty(ts) ? "no saved time" :
    string(length(ts), " saved time", length(ts) == 1 ? "" : "s", " from ", ts[1], " to ", ts[end])
_variables(n::Int) = string(n, " state variable", n == 1 ? "" : "s")
Base.show(io::IO, s::ODESolution) =
    print(io, "ODESolution(", getfield(s, :retcode), ", ", _span_text(getfield(s, :t)), ")")
Base.show(io::IO, ::MIME"text/plain", s::ODESolution) =
    _show_solution(io, getfield(s, :retcode), getfield(s, :t), getfield(s, :u), getfield(s, :naccept), getfield(s, :nf))
function _show_solution(io::IO, retcode::Symbol, ts::Vector{Float64}, us::Vector{Vector{T}}, naccept::Int, nf::Int) where {T}
    print(io, "ODESolution: ", retcode, ", ", _span_text(ts))
    isempty(us) || print(io, ", ", _variables(length(us[1])))
    print(io, "\n  ", naccept, " steps, ", nf, " calls of the right-hand side")
    isempty(us) && return nothing
    print(io, "\n  at the end: ")
    show(IOContext(io, :compact => true, :limit => true), us[end])
    return nothing
end
Base.show(io::IO, prob::ODEProblem) =
    print(io, "ODEProblem(", _variables(length(getfield(prob, :u0))), " over ", getfield(prob, :tspan), ")")
function Base.show(io::IO, ::MIME"text/plain", prob::ODEProblem)
    _show_problem(io, getfield(prob, :u0), getfield(prob, :tspan))
    p = getfield(prob, :p)
    p === nothing && return nothing
    print(io, "\n  parameters: ")
    show(IOContext(io, :compact => true, :limit => true), p)
    return nothing
end
function _show_problem(io::IO, u0::Vector{T}, tspan::Tuple{Float64,Float64}) where {T}
    print(io, "ODEProblem: ", _variables(length(u0)), " from ", tspan[1], " to ", tspan[2], "\n  at the start: ")
    show(IOContext(io, :compact => true, :limit => true), u0)
    return nothing
end
"The solver's solution given its problem, its system, names and saved parameters (the outer layer, W-63)."
(with_problem(s::CoreSolution{T}, prob::ODEProblemTrait{T,P}, sys, names, pt::Vector{Float64}, pu::Vector{P})::ODESolution{T,P}) where {T,P} =
    ODESolution{T,P}(s.t, s.u, s.retcode, s.naccept, s.nreject, s.nf, prob, sys, names, pt, pu, s.interp)

"""
An ODE solver: SciML's algorithms, an open set (move 3). A solver package implements it for its own
algorithm type. `solve_core(a, m, callbacks, opts)` is the solver's driver on the core's problem `m`
(its parameters partially evaluated, W-63), with the core's step callbacks (`StepCallbacks`). `takes_mass_matrix(a)`: whether
it solves `M du/dt = f` for a mass matrix `M` other than the identity (default: no; `solve` and `init`
refuse such a problem for it).
"""
@trait ODEAlgorithm begin
    solve_core(a::ODEAlgorithm, m::CoreProblem{T}, callbacks::StepCallbacks{Vector{T}, Float64}, opts::SolverOptions)::CoreSolution{T} where {T <: StateNumber}
    takes_mass_matrix(a::ODEAlgorithm)::Bool = false
end

"""
A solver whose integrator user code can step (SciML's `init`, `step!`, `solve!`): `init_core(a, m, callbacks,
opts)` returns its integrator at the start of the span, a `CoreIntegrator{U, Float64}` and `StepView{U, Float64}`
for the state type `U`. A capability of the algorithm's type: `init` takes only these.
"""
@trait ODEStepper <: ODEAlgorithm begin
    init_core(a::ODEStepper, m::CoreProblem{T}, callbacks::StepCallbacks{Vector{T}, Float64}, opts::SolverOptions)::CoreIntegrator{Vector{T}, Float64} where {T <: StateNumber}
end

"Run a solver's integrator to the end of its span (the solvers' `solve_core` by steps)."
function run_to_end!(i)
    while advance!(i)
    end
    return core_solution(i)
end

"""
A linear solver an implicit method takes (LinearSolve.jl's algorithms: an open set inside the open set of
algorithms; stage C of move 3). `linfactor(ls, W)` factorizes the matrix of the systems `W x = b` an
implicit method solves at each step (it may overwrite `W`) and returns the factorization, a `Solvable`
(BaseTraits): `solve!(F, x, b)` solves for `x`. LinearAlgebra's factorizations are `Solvable`.
"""
@trait LinearSolver begin
    linfactor(ls::LinearSolver, W::Matrix{Float64})::Solvable{Float64}
end
"Dense LU with partial pivoting, LAPACK's: the default linear solver."
struct DenseLU end
@implement LinearSolver DenseLU begin
    linfactor(ls, W) = lu!(W)
end

"""
A nonlinear solver's state for an implicit stage of size `n`: `nlstage!(c, m, x, z, t, γdt)` solves
`x = z + γdt f(x, t)` for the core's problem `m`, from the iterate in `x`, and returns whether it converged
(OrdinaryDiffEq's NLsolve form). Made by a `NonlinearSolver`'s `nlcache`.
"""
@trait NLCache begin
    nlstage!(c::NLCache, m::CoreProblem{Float64}, x::Vector{Float64}, z::Vector{Float64}, t::Float64, γdt::Float64)::Bool
end
"""
A nonlinear solver the implicit methods take (OrdinaryDiffEq's NLNewton, NLFunctional, …: an open set inside
the implicit methods, itself taking a linear solver; stage D of move 3).
"""
@trait NonlinearSolver begin
    nlcache(nl::NonlinearSolver, n::Int)::NLCache
end
"Newton's method, the problem's Jacobian at every iterate, its linear systems by `linsolve`: the default."
struct Newton{L <: LinearSolver}
    linsolve::L
    maxiters::Int
    tol::Float64
end
# (it keeps the linear solver in the form given)
@unbounded Newton(; linsolve::LinearSolver = DenseLU(), maxiters::IntegerLike = 10, tol::Floatable = 1e-10) = Newton(linsolve, Int(maxiters), Float64(tol))
struct NewtonCache
    ls::LinearSolver
    maxiters::Int
    tol::Float64
    J::Matrix{Float64}
    r::Vector{Float64}
    dx::Vector{Float64}
    fx::Vector{Float64}
end
"""
Newton on `x = z + γdt f(x, t)`: the residual `r = x - z - γdt f(x, t)`, the matrix `W = I - γdt J`
(factorized at every iterate, or with `frozen` only at the first), `x -= W \\ r` until `|r| ≤ tol`.
A helper for nonlinear solvers of the Newton kind, in any package.
"""
function newton_stage!(ls::LinearSolver, J::Matrix{Float64}, r::Vector{Float64}, dx::Vector{Float64}, fx::Vector{Float64},
                       maxiters::Int, tol::Float64, frozen::Bool, m::CoreProblem{Float64}, x::Vector{Float64},
                       z::Vector{Float64}, t::Float64, γdt::Float64)::Bool
    n = length(x)
    local F                          # the factorization of W, a Solvable
    for k in 1:maxiters
        core_rhs!(m, fx, x, t)
        res = 0.0
        @inbounds for i in 1:n
            r[i] = x[i] - z[i] - γdt * fx[i]
            res = max(res, abs(r[i]))
        end
        res <= tol && return true
        if k == 1 || !frozen
            core_jacobian!(m, J, x, t)
            @inbounds for j in 1:n, i in 1:n
                J[i, j] = (i == j ? 1.0 : 0.0) - γdt * J[i, j]
            end
            F = linfactor(ls, J)
        end
        ldiv!(dx, F, r)
        @inbounds for i in 1:n
            x[i] -= dx[i]
        end
    end
    return false
end
@implement NLCache NewtonCache begin
    nlstage!(c, m, x, z, t, γdt) = newton_stage!(c.ls, c.J, c.r, c.dx, c.fx, c.maxiters, c.tol, false, m, x, z, t, γdt)
end
@implement NonlinearSolver Newton{L} where {L} begin
    nlcache(nl, n) = NewtonCache(nl.linsolve, nl.maxiters, nl.tol, zeros(n, n), zeros(n), zeros(n), zeros(n))
end

"""
Tsit5's state between steps, with its problem and the driver's state (SciML's integrator keeps both). Its type
holds the element type and the core's problem type, nothing else: the parameters stay in the outer layer
(W-63), and the callbacks are stored by their trait (`Vector{StepCallback{…}}`), so their types do not
reach it. `uprev`, `kprev` and `tprev` are the last accepted step's start, for `interp!`.
"""
mutable struct Tsit5Integrator{T <: StateNumber,M <: CoreProblem{T}}
    const m::M
    const u::Vector{T}
    const uprev::Vector{T}
    t::Float64
    dt::Float64
    u_modified::Bool
    terminated::Bool
    const k1::Vector{T}
    const k2::Vector{T}
    const k3::Vector{T}
    const k4::Vector{T}
    const k5::Vector{T}
    const k6::Vector{T}
    const k7::Vector{T}
    const tmp::Vector{T}
    const unew::Vector{T}
    const utilde::Vector{T}
    qold::Float64
    naccept::Int
    nreject::Int
    nf::Int
    tprev::Float64
    const kprev::Vector{T}
    const tstops::Vector{Float64}
    const callbacks::Vector{StepCallback{Vector{T},Float64}}
    const events::Vector{StepEvent{Vector{T},Float64}}
    const ev::EventState
    # the driver's state between steps
    iv::Union{Nothing,Dynamic{StepView{Vector{T},Float64}}}   # the integrator as its callbacks see it
    const opts::SolverOptions
    const tf::Float64
    dtnext::Float64                  # the step to try next
    const ts::Vector{Float64}        # the saved times and states
    const us::Vector{Vector{T}}
    isave::Int                       # the next of `opts.saveat`
    iters::Int
    retcode::Symbol                  # :Default while it runs; :MaxIters
    dt_reset::Bool                   # `auto_dt_reset!`: the next step's size estimated again
    const dense::Union{Nothing,Tsit5Steps{T}}     # the steps, for dense output (`opts.dense`)
end
step_tstop!(i::Tsit5Integrator, τ::Float64) = (_add_tstop!(i.tstops, i.t, τ); nothing)
step_terminate!(i::Tsit5Integrator) = (i.terminated = true; nothing)
"The state at `τ` within the last accepted step, by Tsit5's interpolant (as for `saveat`): its stages stay until the next step."
step_interp!(i::Tsit5Integrator{T}, out::Vector{T}, τ::Float64) where {T} =
    (tsit5_interp!(out, (τ - i.tprev) / i.dt, i.dt, i.uprev, _stages(i)); nothing)
"The last accepted step's stages: `kprev` is `f` at its start (`k1` is `f` at its end by then)."
_stages(i::Tsit5Integrator) = (i.kprev, i.k2, i.k3, i.k4, i.k5, i.k6, i.k7)
step_dt_reset!(i::Tsit5Integrator) = (i.dt_reset = true; nothing)
@implement CoreIntegrator{Vector{T},Float64} Tsit5Integrator{T,M} where {T,M} begin
    advance!(i) = tsit5_advance!(i)
    core_solution(i) = CoreSolution{T}(i.ts, i.us, _retcode(i), i.naccept, i.nreject, i.nf, _steps(i.dense))
end
"A solver's steps, which the solution keeps as given (a plain member of `Interpolant`), or `nothing` where it kept none or took no step."
_steps(::Nothing) = nothing
_steps(d) = isempty(d.t0) ? nothing : d
"A driver's return code: `:Terminated`, `:MaxIters`, `:Success` at the span's end, `:Default` while it runs."
_retcode(i) = i.terminated ? :Terminated : i.retcode !== :Default ? i.retcode : i.t >= i.tf ? :Success : :Default

"Insert `τ` into the sorted times the solver must step to; a time not ahead of `t` is ignored."
function _add_tstop!(tstops::Vector{Float64}, t::Float64, τ::Float64)
    τ > t || return nothing
    k = searchsortedfirst(tstops, τ)
    (k <= length(tstops) && tstops[k] == τ) || insert!(tstops, k, τ)
    return nothing
end

# --- Tsit5 (tableau from OrdinaryDiffEqTsit5 2.0.0, Tsitouras 2011) -------------------------------

const c1, c2, c3, c4 = 0.161, 0.327, 0.9, 0.9800255409045097
const a21 = 0.161
const a31, a32 = -0.008480655492356989, 0.335480655492357
const a41, a42, a43 = 2.8971530571054935, -6.359448489975075, 4.3622954328695815
const a51, a52, a53, a54 = 5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525
const a61, a62, a63, a64, a65 = 5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383
const a71, a72, a73, a74, a75, a76 = 0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774
const bt1, bt2, bt3, bt4 = -0.00178001105222577714, -0.0008164344596567469, 0.007880878010261995, -0.1447110071732629
const bt5, bt6, bt7 = 0.5823571654525552, -0.45808210592918697, 0.015151515151515152

"One Tsit5 step of size `dt` from `i.u` (with `i.k1 = f(u, t)`): the candidate in `i.unew`, `i.k7 = f(unew, t + dt)`; returns the error estimate."
function tsit5_step!(m::CoreProblem{T}, i::Tsit5Integrator{T}, dt::Float64, abstol::Float64, reltol::Float64) where {T}
    u, t = i.u, i.t
    k1, k2, k3, k4, k5, k6, k7, tmp, unew = i.k1, i.k2, i.k3, i.k4, i.k5, i.k6, i.k7, i.tmp, i.unew
    @inbounds for j in eachindex(u); tmp[j] = u[j] + dt * a21 * k1[j]; end
    core_rhs!(m, k2, tmp, t + c1 * dt)
    @inbounds for j in eachindex(u); tmp[j] = u[j] + dt * (a31 * k1[j] + a32 * k2[j]); end
    core_rhs!(m, k3, tmp, t + c2 * dt)
    @inbounds for j in eachindex(u); tmp[j] = u[j] + dt * (a41 * k1[j] + a42 * k2[j] + a43 * k3[j]); end
    core_rhs!(m, k4, tmp, t + c3 * dt)
    @inbounds for j in eachindex(u); tmp[j] = u[j] + dt * (a51 * k1[j] + a52 * k2[j] + a53 * k3[j] + a54 * k4[j]); end
    core_rhs!(m, k5, tmp, t + c4 * dt)
    @inbounds for j in eachindex(u)
        tmp[j] = u[j] + dt * (a61 * k1[j] + a62 * k2[j] + a63 * k3[j] + a64 * k4[j] + a65 * k5[j])
    end
    core_rhs!(m, k6, tmp, t + dt)
    @inbounds for j in eachindex(u)
        unew[j] = u[j] + dt * (a71 * k1[j] + a72 * k2[j] + a73 * k3[j] + a74 * k4[j] + a75 * k5[j] + a76 * k6[j])
    end
    core_rhs!(m, k7, unew, t + dt)
    i.nf += 6
    # the embedded error, as OrdinaryDiffEq's calculate_residuals with the RMS norm
    acc = 0.0
    @inbounds for j in eachindex(u)
        e = dt * (bt1 * k1[j] + bt2 * k2[j] + bt3 * k3[j] + bt4 * k4[j] + bt5 * k5[j] + bt6 * k6[j] + bt7 * k7[j])
        sc = abstol + max(abs(primal(u[j])), abs(primal(unew[j]))) * reltol
        acc += abs2(primal(e) / sc)
    end
    return sqrt(acc / length(u))
end

"Hairer's initial step size (Solving ODEs I, II.4), as OrdinaryDiffEq's `ode_determine_initdt` in its simple form."
function initdt(m::CoreProblem{T}, i::Tsit5Integrator{T}, tdir::Float64, opts::SolverOptions) where {T}
    u, f0, t = i.u, i.k1, i.t
    sc(x) = opts.abstol + abs(primal(x)) * opts.reltol
    d0 = sqrt(sum(abs2(primal(u[j]) / sc(u[j])) for j in eachindex(u)) / length(u))
    d1 = sqrt(sum(abs2(primal(f0[j]) / sc(u[j])) for j in eachindex(u)) / length(u))
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min(h0, opts.dtmax)
    tmp = i.tmp
    @inbounds for j in eachindex(u); tmp[j] = u[j] + h0 * f0[j]; end
    f1 = i.utilde                    # scratch: the last step's stages stay for its interpolant
    core_rhs!(m, f1, tmp, t + h0)
    i.nf += 1
    d2 = sqrt(sum(abs2(primal(f1[j] - f0[j]) / sc(u[j])) for j in eachindex(u)) / length(u)) / h0
    h1 = max(d1, d2) <= 1e-15 ? max(1e-6, h0 * 1e-3) : (0.01 / max(d1, d2))^(1 / 5)
    return min(100 * h0, h1, opts.dtmax)
end

# Tsit5's free interpolant: the coefficients of OrdinaryDiffEqTsit5 2.1.5's `Tsit5Interp` (Tsitouras 2011), at
# Float64; the weight of stage i at θ is θ (ri1 + ri2 θ + ri3 θ² + ri4 θ³), ri1 = 0 for i > 1
const r11, r12, r13, r14 = 1.0, -2.763706197274826, 2.9132554618219126, -1.0530884977290216
const r22, r23, r24 = 0.13169999999999998, -0.2234, 0.1017
const r32, r33, r34 = 3.9302962368947516, -5.941033872131505, 2.490627285651253
const r42, r43, r44 = -12.411077166933676, 30.33818863028232, -16.548102889244902
const r52, r53, r54 = 37.50931341651104, -88.1789048947664, 47.37952196281928
const r62, r63, r64 = -27.896526289197286, 65.09189467479366, -34.87065786149661
const r72, r73, r74 = 1.5, -4.0, 2.5

"""
Tsit5's own interpolant (the free fourth-order continuous extension, OrdinaryDiffEq's for Tsit5) at `θ` within a
step of size `dt` from `u0`, with the step's seven stages `k`.
"""
function tsit5_interp!(out::Vector{T}, θ::Float64, dt::Float64, u0::Vector{T}, k::NTuple{7,Vector{T}}) where {T <: StateNumber}
    θ2 = θ * θ
    b1 = θ * evalpoly(θ, (r11, r12, r13, r14))
    b2 = θ2 * evalpoly(θ, (r22, r23, r24))
    b3 = θ2 * evalpoly(θ, (r32, r33, r34))
    b4 = θ2 * evalpoly(θ, (r42, r43, r44))
    b5 = θ2 * evalpoly(θ, (r52, r53, r54))
    b6 = θ2 * evalpoly(θ, (r62, r63, r64))
    b7 = θ2 * evalpoly(θ, (r72, r73, r74))
    k1, k2, k3, k4, k5, k6, k7 = k
    @inbounds for j in eachindex(out)
        out[j] = u0[j] + dt * (k1[j] * b1 + k2[j] * b2 + k3[j] * b3 + k4[j] * b4 + k5[j] * b5 + k6[j] * b6 + k7[j] * b7)
    end
    return out
end
# Tsit5's dense output, by its interpolant (after it: the implementation's check infers the result)
@implement Interpolant{Vector{T},Float64} Tsit5Steps{T} where {T} begin
    interpolate(d, τ) = (k = dense_step(d.t1, τ);
                         tsit5_interp!(similar(d.u0[k]), (τ - d.t0[k]) / d.dt[k], d.dt[k], d.u0[k], d.k[k]))
end

# --- the driver ---------------------------------------------------------------------------------

"""
    check_properties(prob, alg)

The front end's check of a problem's optional properties against the algorithm (open issue 119): a mass
matrix other than the identity (`HasMassMatrix`, of the problem or of its function) is refused unless the
algorithm takes one (`takes_mass_matrix`); solving the problem as an ODE would ignore it. A Jacobian
prototype is a hint, not checked: a solver that does not use one computes the same Jacobian dense.
"""
function check_properties(prob, alg::ODEAlgorithm)
    _has_identity_mass(prob) || takes_mass_matrix(alg) || _refuse_mass_matrix()
    return nothing
end
# TDE's own problem knows it from its construction, where the function's type is known
_has_identity_mass(prob::ODEProblem) = getfield(prob, :mass_identity)
_has_identity_mass(prob) = _is_identity(_mass_matrix(prob))::Bool
@noinline _refuse_mass_matrix() = throw(ArgumentError(
    "the algorithm takes no mass matrix, and this problem has one other than the identity (from its function's " *
    "or its own `HasMassMatrix`): a DAE, which solving as an ODE would get wrong. Use an algorithm that takes " *
    "mass matrices (`takes_mass_matrix`)."))
"The callbacks of a solve: the problem's (`HasCallbacks`), then the ones given (SciML's `CallbackSet(prob.callback, callback)`)."
function _all_callbacks(prob, given::EnteredCallbacks{U,T,P}) where {U,T,P}
    e = enter_callbacks(_problem_callbacks(prob), U, P)
    return isempty(e) ? given : enter_callbacks!(e, given)
end
"A problem's system names, as its solution and integrator keep them: TDE's own problem keeps them from its construction."
_problem_names(prob::ODEProblem, @nospecialize(sys)) = getfield(prob, :names)
_problem_names(prob, @nospecialize(sys)) = _names(sys)

"""
    solve_ode(prob, alg, callbacks, opts) -> ODESolution

Solve a problem of any type that implements `ODEProblemTrait`, the outer layer (W-63): the problem's
properties checked against the algorithm (`check_properties`), its functions partially evaluated on its
parameters (`core_problem`), its callbacks and the user's (`DiscreteCallback`, `ContinuousCallback`, values
of callback types, in any form `enter_callbacks` takes) entered at the problem's types and adapted to the core
(`adapt_callbacks!`), then the
algorithm's driver (`solve_core`), which never sees the parameters' type. What depends on the parameters'
type is this function and the adapters: a few constructors and closures. With callbacks, the parameters are
saved at the start and wherever a callback calls `save_discretes!`.
"""
# (unbounded on purpose, traits §7.3: the problem's type is the caller's, and `core_problem` keeps a compiled function of it)
@unbounded solve_ode(prob::ODEProblemTrait{T,P}, alg::ODEAlgorithm, callbacks, opts::SolverOptions) where {T,P} =
    solve_ode(prob, alg, enter_callbacks(callbacks, Vector{T}, P), opts)
@unbounded function solve_ode(prob::ODEProblemTrait{T,P}, alg::ODEAlgorithm, callbacks::EnteredCallbacks{Vector{T},Float64,P}, opts::SolverOptions) where {T,P}
    check_properties(prob, alg)
    m = core_problem(prob)
    cbs = _all_callbacks(prob, callbacks)
    sys = _system(prob)
    names = _problem_names(prob, sys)
    isempty(cbs) && return with_problem(solve_core(alg, m, StepCallbacks{Vector{T},Float64}(), opts), prob, sys, names,
                                        Float64[], P[])
    pi = param_integrator(prob.u0, prob.p, prob.tspan[1], sys, names, true)
    return with_problem(solve_core(alg, m, adapt_callbacks!(pi, cbs), opts), prob, sys, names, pi.pt, pi.pu)
end

"""
    init_ode(prob, alg, callbacks, opts) -> ParamIntegrator

SciML's `init`: as `solve_ode`, but the solver's integrator at the start of the span (`init_core`, an
`ODEStepper`'s) is returned in the outer layer's integrator, for `step!` and `solve!`. The integrator's type
is `ParamIntegrator{Vector{T}, Float64, P}`, whatever the algorithm, the function and the callbacks.
"""
@unbounded init_ode(prob::ODEProblemTrait{T,P}, alg::ODEStepper, callbacks, opts::SolverOptions) where {T,P} =
    init_ode(prob, alg, enter_callbacks(callbacks, Vector{T}, P), opts)
@unbounded function init_ode(prob::ODEProblemTrait{T,P}, alg::ODEStepper, callbacks::EnteredCallbacks{Vector{T},Float64,P}, opts::SolverOptions) where {T,P}
    check_properties(prob, alg)
    m = core_problem(prob)
    cbs = _all_callbacks(prob, callbacks)
    sys = _system(prob)
    pi = param_integrator(prob.u0, prob.p, prob.tspan[1], sys, _problem_names(prob, sys), true)
    core = init_core(alg, m, isempty(cbs) ? StepCallbacks{Vector{T},Float64}() : adapt_callbacks!(pi, cbs), opts)
    return attach!(pi, core, prob)
end
"The solver's integrator and the problem, in the outer layer's integrator."
function attach!(pi::ParamIntegrator{U,T,P}, core::CoreIntegrator{U,T}, @nospecialize(prob)) where {U,T,P}
    pi.core = Dynamic{CoreIntegrator{U,T}}(core)
    pi.prob = prob
    _sync_in!(pi, core)
    return pi
end

"""
    step!(integ)
    step!(integ, dt, stop_at_tdt = false)

SciML's `step!` on an integrator from `init`: one accepted step, with its events, saves and callbacks; or
steps until `integ.t` reaches `integ.t + dt`, exactly when `stop_at_tdt` (a time to stop at). At the end of
the span, or once terminated, it does nothing.
"""
step!(i::ParamIntegrator) = (_advance!(i); nothing)
function step!(i::ParamIntegrator{U,T}, dt::Float64, stop_at_tdt::Bool = false) where {U,T <: FloatLike}
    dt > 0 || throw(ArgumentError("step!: dt must be positive, got $dt"))
    τ = i.t + convert(T, dt)
    stop_at_tdt && add_tstop!(i, τ)
    while i.t < τ && _advance!(i)
    end
    return nothing
end
function _advance!(i::ParamIntegrator{U,T}) where {U,T}
    core = i.core
    core === nothing && throw(ArgumentError("step!: an integrator made by `init`"))
    sv = i.sv::Dynamic{StepView{U,T}}
    _sync_out!(i, sv)                      # the flags the user set (`u_modified`, `terminated`)
    ok = advance!(core::Dynamic{CoreIntegrator{U,T}})
    _sync_in!(i, sv)
    return ok
end
"""
    solve!(integ) -> ODESolution

SciML's `solve!`: steps the integrator from `init` to the end of its span (or until terminated) and returns
the solution, saved from the start.
"""
function solve!(i::ParamIntegrator{U,T}) where {U,T}
    while _advance!(i)
    end
    core = i.core::Dynamic{CoreIntegrator{U,T}}
    return with_problem(core_solution(core), i.prob, i.sys, i.names, i.pt, i.pu)
end

#     solve_core(Tsit5(), m::CoreProblem, callbacks, opts) -> CoreSolution
#
# Integrate the core's problem from `m.u0` over `m.tspan` with Tsit5 and a PI step-size controller;
# `callbacks` are the core's (`StepCallbacks`: the adapted user's callbacks, by their traits). The element
# type `T` is the state's: `Float64`, `Float32`, or a dual number for a gradient through the solve; the
# step-size control reads primal values, so a gradient follows the primal solve's steps. Callbacks take
# `Float64` states. The driver is its integrator's `advance!`, one accepted step at a time: `solve` runs it
# to the end, `init` returns it.
solve_core(a::Tsit5, m::CoreProblem{T}, callbacks::StepCallbacks{Vector{T},Float64}, opts::SolverOptions) where {T <: StateNumber} =
    run_to_end!(tsit5_init(m, m.u0, m.tspan, callbacks, opts))
init_core(a::Tsit5, m::CoreProblem{T}, callbacks::StepCallbacks{Vector{T},Float64}, opts::SolverOptions) where {T <: StateNumber} =
    tsit5_init(m, m.u0, m.tspan, callbacks, opts)
@implement ODEAlgorithm Tsit5
@implement ODEStepper Tsit5

"""
Tsit5's `init`: the integrator at `T` with its problem, the core's callbacks kept (their two vectors), the
times to stop at, the callbacks' `initialize`, `f(u0, t0)`, the first step's size, the first save and the
continuous callbacks' conditions at the start. Its type is `Tsit5Integrator{T, M}` whatever the callbacks and the
parameters.
"""
function tsit5_init(m::CoreProblem{T}, u0::Vector{T}, tspan::Tuple{Float64,Float64}, callbacks::StepCallbacks{Vector{T},Float64},
                    opts::SolverOptions = DEFAULT_OPTIONS) where {T}
    t0, tf = tspan
    n = length(u0)
    T === Float64 || isempty(callbacks) || throw(ArgumentError("callbacks take Float64 states; this solve has $T"))
    d, c = callbacks.discrete, callbacks.continuous
    z() = zeros(T, n)
    i = Tsit5Integrator{T,typeof(m)}(m, copy(u0), copy(u0), t0, 0.0, false, false,
                                     z(), z(), z(), z(), z(), z(), z(), z(), z(), z(), 1e-4, 0, 0, 0,
                                     t0, z(), Float64[], d, c, EventState(c),
                                     nothing, opts, tf, 0.0, Float64[], Vector{T}[], 1, 0, :Default, false,
                                     opts.dense ? Tsit5Steps{T}() : nothing)
    iv = Dynamic{StepView{Vector{T},Float64}}(i)
    i.iv = iv
    for τ in opts.tstops
        _add_tstop!(i.tstops, t0, τ)
    end
    isempty(callbacks) || initialize_step_callbacks!(i.callbacks, i.events, i.u, i.t, iv)
    i.u_modified = false
    core_rhs!(m, i.k1, i.u, t0)
    i.nf += 1
    i.dtnext = initdt(m, i, 1.0, opts)
    _save_start!(i.ts, i.us, i.u, t0, opts.saveat) && (i.isave = 2)
    events_at!(i.events, i.ev, i.u, i.t, iv)
    return i
end
"The first save: the state at `t0`, unless `saveat` starts later; `true` when `saveat`'s first time is `t0`."
function _save_start!(ts::Vector{Float64}, us::Vector{Vector{T}}, u::Vector{T}, t0::Float64, saveat::Vector{Float64}) where {T}
    if isempty(saveat) || saveat[1] == t0
        push!(ts, t0); push!(us, copy(u))
    end
    return !isempty(saveat) && saveat[1] == t0
end
"""
The saves after an accepted step (SciML's `savevalues!`), shared by the solvers: without `saveat` the state at the
step's end; with it, the times of `saveat` the step reached, by the solver's interpolant (`step_interp!`), the state
itself at a time equal to the step's end. Returns whether the state at `i.t` was saved (every step, or a time of
`saveat`): a callback's save before its affect is then not repeated.
"""
function save_step!(i)
    saveat = i.opts.saveat
    if isempty(saveat)
        push!(i.ts, i.t); push!(i.us, copy(i.u))
        return true
    end
    exact = false
    while i.isave <= length(saveat) && saveat[i.isave] <= i.t
        τ = saveat[i.isave]
        if τ == i.t
            push!(i.us, copy(i.u)); exact = true
        else
            out = similar(i.u); step_interp!(i, out, τ); push!(i.us, out)
        end
        push!(i.ts, τ)
        i.isave += 1
    end
    return exact
end
"""
Save the state at `i.t`: an event's saves before and after its affect (SciML's `save_positions`, at their
default): before it unless the step's saves just saved that state, after it where the affect left the state
modified (a continuous callback) or always (a discrete one).
"""
save_state!(i) = (push!(i.ts, i.t); push!(i.us, copy(i.u)); nothing)

"Every callback's conditions at the state `(u, t)`, as the last accepted point's (a solver's start, a state changed)."
function events_at!(events::Vector{StepEvent{U,T}}, ev::EventState, u::U, t::T, iv::Dynamic{StepView{U,T}}) where {U,T}
    for k in eachindex(events)
        step_event_condition!(events[k], ev.prev[k], u, t, iv)
    end
    return nothing
end
"""
After callback `ke`'s event at `(u, t)`: every callback's conditions there; those of `ke` that crossed are read a little
into the next step (`NaN`, SciML's repeat nudge).
"""
function events_after!(events::Vector{StepEvent{U,T}}, ev::EventState, ke::Int, u::U, t::T, iv::Dynamic{StepView{U,T}}) where {U,T}
    events_at!(events, ev, u, t, iv)
    p, sg = ev.prev[ke], ev.signs[ke]
    for j in eachindex(sg)
        sg[j] != 0 && (p[j] = NaN)
    end
    return nothing
end

"""
The time of a sign change of condition `j` of a continuous callback within `(tl, tr]`, `gl` its value at `tl`:
bisection on the solver's interpolant, to the resolution of `Float64`, every condition evaluated into `buf`; returns
the last time found on `tl`'s side, so the state there has not crossed. (The same text as PlainODE's, by condition.)
"""
function event_time(cb, j::Int, buf::Vector{Float64}, iv, out, tl::Float64, tr::Float64, gl::Float64)
    for _ in 1:100
        tm = (tl + tr) / 2
        (tm <= tl || tm >= tr) && break
        step_interp!(iv, out, tm)
        step_event_condition!(cb, buf, out, tm, iv)
        gm = buf[j]
        if gm != 0 && (gm > 0) == (gl > 0)
            tl = tm
        else
            tr = tm
        end
    end
    return tl
end

"""
The continuous callbacks' events within the step just accepted (`[tprev, t]`): each condition's sign change, its
callback's conditions evaluated once per point, located by bisection on the interpolant (`event_time`). Returns the
callback of the earliest event (`0`: none) and its time; that callback's signs mark its conditions that cross at that
time (`1` rising, `-1` falling). A condition just after its callback's event (`NaN`) is read a little into the step
(SciML's repeat nudge). Shared by the solvers.
"""
function locate_events!(events::Vector{StepEvent{U,Float64}}, ev::EventState, iv::StepView{U,Float64}, u::U, utilde::U,
                        tprev::Float64, t::Float64, dt::Float64) where {U}
    ke, te = 0, t
    tn = tprev + dt / 100
    for k in eachindex(events)
        cb, g, g0s, sg = events[k], ev.cur[k], ev.prev[k], ev.signs[k]
        step_event_condition!(cb, g, u, t, iv)
        if any(isnan, g0s)                   # the step after this callback's event: its conditions a
            step_interp!(iv, utilde, tn)     # little into the step (SciML's repeat nudge)
            step_event_condition!(cb, ev.nudge[k], utilde, tn, iv)
        end
        fill!(sg, Int8(0))
        tk = Inf
        for j in eachindex(g)
            g0, tl = g0s[j], tprev
            isnan(g0) && ((g0, tl) = (ev.nudge[k][j], tn))
            if g0 != 0 && (g[j] == 0 || (g[j] > 0) != (g0 > 0))
                tj = event_time(cb, j, ev.bis[k], iv, utilde, tl, t, g0)
                tj < tk && (tk = tj; fill!(sg, Int8(0)))
                tj == tk && (sg[j] = g0 < 0 ? Int8(1) : Int8(-1))
            end
        end
        tk < Inf && (ke == 0 || tk < te) && ((ke, te) = (k, tk))
        copyto!(g0s, g)
    end
    return ke, te
end

"""
Tsit5's `advance!`: one accepted step (rejected attempts within it), its continuous callbacks' events, the saves,
then the discrete callbacks; `false` when it cannot step (the span's end, terminated, `maxiters`). A state the
user changed between steps (`u_modified`) and `auto_dt_reset!` are taken first.
"""
function tsit5_advance!(i::Tsit5Integrator{T}) where {T}
    m, opts, tf = i.m, i.opts, i.tf
    iv = i.iv::Dynamic{StepView{Vector{T},Float64}}
    events = i.events
    if i.u_modified                                  # changed between steps: f(u, t) and the conditions again
        core_rhs!(m, i.k1, i.u, i.t)
        i.nf += 1
        events_at!(events, i.ev, i.u, i.t, iv)
        i.u_modified = false
    end
    if i.dt_reset                                    # `auto_dt_reset!`: the step's size from the state
        i.dtnext = initdt(m, i, 1.0, opts)
        i.dt_reset = false
    end
    dt = i.dtnext
    # PI controller, OrdinaryDiffEq's defaults for a 5th-order method
    beta1, beta2, gamma, qmin, qmax = 7 / 50, 2 / 25, 0.9, 0.2, 10.0
    while i.t < tf && !i.terminated
        i.iters += 1
        if i.iters > opts.maxiters
            i.retcode = :MaxIters
            break
        end
        dt = min(dt, tf - i.t)
        tstop_hit = false
        if !isempty(i.tstops) && i.tstops[1] - i.t <= dt
            dt = i.tstops[1] - i.t
            tstop_hit = true
        end
        EEst = tsit5_step!(m, i, dt, opts.abstol, opts.reltol)
        q11 = EEst^beta1
        if EEst <= 1.0
            # accept: advance, the continuous callbacks' events, save, then the discrete callbacks
            tnew = tstop_hit ? i.tstops[1] : i.t + dt
            copyto!(i.uprev, i.u)
            copyto!(i.kprev, i.k1)
            copyto!(i.u, i.unew)
            copyto!(i.k1, i.k7)
            i.tprev = i.t
            i.t = tnew
            i.dt = dt
            i.naccept += 1
            ke = 0
            if T === Float64 && !isempty(events)
                ke, te = locate_events!(events, i.ev, iv, i.u, i.utilde, i.tprev, i.t, i.dt)
                if ke != 0                                   # the integrator moves to the earliest event
                    step_interp!(iv, i.utilde, te)
                    copyto!(i.u, i.utilde)
                    i.t = te
                end
            end
            i.dense === nothing || push_step!(i.dense, i.tprev, i.t, dt, i.uprev, _stages(i))
            tstop_hit && ke == 0 && popfirst!(i.tstops)      # a tstop behind an event stays
            saved = save_step!(i)
            if ke != 0
                saved || save_state!(i)                      # the state before the affect
                i.u_modified = true
                step_event_affect!(events[ke], iv, i.ev.signs[ke])   # told which of its conditions crossed
                i.u_modified && save_state!(i)               # and after it
                saved = false
                core_rhs!(m, i.k1, i.u, i.t)                     # the time moved back: f(u, t) again
                i.nf += 1
                i.u_modified = false
                events_after!(events, i.ev, ke, i.u, i.t, iv)   # the conditions again at the event's state;
                                                             # the crossed ones a little into the next step
            end
            T === Float64 && for cb in i.callbacks
                if step_condition(cb, i.u, i.t, iv)
                    saved || save_state!(i)                  # the state before the affect
                    i.u_modified = true
                    step_affect!(cb, iv)
                    if i.u_modified
                        core_rhs!(m, i.k1, i.u, i.t)          # the state changed: f(u, t) again
                        i.nf += 1
                        i.u_modified = false
                    end
                    save_state!(i)                           # and after it
                    saved = false
                end
                i.terminated && break
            end
            q = clamp(q11 / i.qold^beta2 / gamma, 1 / qmax, 1 / qmin)
            dt = ke == 0 ? min(dt / q, opts.dtmax) : dt   # after an event, the step's own size (SciML's `dtrelax = 1`)
            i.qold = max(EEst, 1e-4)
            i.dtnext = dt
            return true
        else
            i.nreject += 1
            dt = dt / min(1 / qmin, q11 / gamma)
        end
    end
    i.dtnext = dt
    return false
end

