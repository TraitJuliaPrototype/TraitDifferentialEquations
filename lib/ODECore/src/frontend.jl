# The front end of the problem types, in their owner (SciML's move 3; E-159, stage B): `ODEFunction` and the
# constructor of `ODEProblem` from a plain function, as SciMLBase holds them. Part of the trait module.
using LinearAlgebra: I, UniformScaling

"""
    ODEFunction(f; jac = nothing, mass_matrix, sys, jac_prototype)

SciML's record of the user's functions: the right-hand side `f(du, u, p, t)`, optionally its
Jacobian `jac(J, u, p, t)` in `u`, and the function's optional properties: a mass matrix, the system
object, a Jacobian prototype. Each defaults to what `f` carries (`HasMassMatrix`, `HasSystem`,
`HasJacobianPrototype`; the identity, `nothing`, `nothing` otherwise), so `ODEFunction(model)` keeps a
callable model's properties. A plain record: it has no parameter for the state's or the parameters'
type, so it keeps the functions as given; `ODEProblem` enters them at its bounded parameters, where those
types are known, in the form the record holds them: a plain function boxed, a wrapper kept (open issue 159). It is callable as `f` is (SciML's is), and carries its properties (it implements the
three traits).
"""
struct ODEFunction{F,TJ,TMM}
    f::F
    jac::TJ
    mass_matrix::TMM
    sys::Any                         # the system object (an `IndexProvider` such as a `SymbolCache`, a model), or `nothing`
    jac_prototype::Any               # a sparsity prototype, or `nothing`
end
Base.@nospecializeinfer ODEFunction(@nospecialize(f); @nospecialize(jac = nothing), @nospecialize(mass_matrix = _mass_matrix(f)),
                                    @nospecialize(sys = _system(f)), @nospecialize(jac_prototype = _jac_prototype(f))) =
    ODEFunction(_called(f), jac === nothing ? nothing : _called(jac), mass_matrix, sys, jac_prototype)
(f::ODEFunction)(du, u, p, t) = f.f(du, u, p, t)
# the record takes any value that is called: one whose type does not declare that (a model of a package without traits) is held in
# a callable that calls it, as a closure of the user's would. Its call is known when it runs, as that of any function given
struct Called
    f::Any
end
(c::Called)(a, u, p, t) = c.f(a, u, p, t)
@implement Callable Called
_called(@nospecialize(f)) = f isa Callable ? f : Called(f)
# a callable type that is no `Function` joins `Callable` by its declaration (traits §9): `ODEProblem` takes it at
# its `Callable` argument, as it takes a function
@implement Callable ODEFunction{F,TJ,TMM} where {F,TJ,TMM}
@implement HasMassMatrix ODEFunction{F,TJ,TMM} where {F,TJ,TMM} begin
    mass_matrix(f) = f.mass_matrix
end
@implement HasSystem ODEFunction{F,TJ,TMM} where {F,TJ,TMM} begin
    system(f) = f.sys
end
@implement HasJacobianPrototype ODEFunction{F,TJ,TMM} where {F,TJ,TMM} begin
    jac_prototype(f) = f.jac_prototype
end

"""
    ODEProblem(f, u0, tspan, p = nothing; callback = nothing)
    ODEProblem(ODEFunction(f; jac), u0, tspan, p = nothing; callback = nothing)

A problem in SciML's form: `f(du, u, p, t)` in place, an initial state, a time span, parameters.
The state keeps its element type (`Float32` stays `Float32`), or takes the parameters' dual type
for a gradient in `p`, as SciML promotes it. The function is a trait argument of this
constructor, `Callable` at `(Vector{T}, Vector{T}, P, Float64) -> Nothing` (traits §8.2), and the problem
takes it as dynamic: a plain function is boxed, `Dynamic{Callable{…}}`, so the solver's code is compiled once per state and
parameter type, never per function; `ODEProblem(compiled_for(f), …)` passes the wrapper, so the solver is
compiled for the function, with `f` inferred into it. The problem keeps it partially evaluated on the parameters,
in the form it was given. A Jacobian given in an `ODEFunction` is entered at `(Matrix{T}, Vector{T}, P, Float64) ->
Nothing` in the form the record holds it, and Rodas5 calls it instead of differentiating `f`.

The function's optional properties are read here, from the `ODEFunction` or from the function itself
(open issue 119): its mass matrix, system object and Jacobian prototype. The problem keeps them;
`solve` and `init` refuse a mass matrix other than the identity for an algorithm that takes none. The
callbacks given (one, a tuple or a vector) are entered at the problem's types and kept (`enter_callbacks`):
`solve` and `init` take them before their own.
"""
# The front end is typed: each method's result is a concrete `ODEProblem{T, P, F, J}` that its caller's code knows,
# so a program that makes a problem and solves it is fully typed (traits §14). What is compiled once is decided by
# the value: a box, `Dynamic{Callable{…}}`, one type for every function; a wrapper, `Compiled{…}`, the function's type.

# the constructor with a trait argument (traits §8.2): the function's signature is checked where it enters, its variables from
# `u0` and `p`, and it is taken as dynamic unless its caller gave it by `compiled_for`. It is typed by a variable of its own,
# as the model it may be is asked for its properties. Unbounded on purpose (§7.3): an adapter, it stores the function in the form it is given
@unbounded ODEProblem(f::F, u0::AbstractVector{T}, tspan, p::P; callback = nothing) where {T,P,F <: Callable{RHSSig{P,T},Nothing}} =
    _ode_problem(default_dynamic(Callable{RHSSig{P,T},Nothing}, f), u0, tspan, p, callback)
@unbounded _ode_problem(f::Callable, u0::AbstractVector, tspan, p, callback) =
    _problem_of(f, unwrap(f), _state(u0, p), _span(tspan), p, callback)
# without parameters
ODEProblem(f::F, u0::AbstractVector{T}, tspan; callback = nothing) where {T,F <: Callable{RHSSig{Nothing,T},Nothing}} =
    ODEProblem(f, u0, tspan, nothing; callback)
# a function or a model in the form `k` it was given (a box, a wrapper): its properties are the object's own
_problem_of(k, f, u::Vector{T}, ts::Tuple{Float64,Float64}, p::P, callback) where {T <: StateNumber,P} =
    _entered(k, core_no_jacobian, u, ts, p, _system(f), _mass_matrix(f), _jac_prototype(f), enter_callbacks(callback, Vector{T}, P))
# SciML's record (a `Callable` by its declaration), boxed or wrapped as a whole: its functions in the forms the record holds
# them (open issue 159: `ODEFunction(f; jac = compiled_for(j))` keeps `j` compiled); its properties are the record's
_problem_of(k, f::ODEFunction, u::Vector{T}, ts::Tuple{Float64,Float64}, p::P, callback) where {T <: StateNumber,P} =
    _entered(f.f::Callable, _core_jacobian(f.jac::Union{Nothing,Callable}, p, u), u, ts, p, f.sys, f.mass_matrix, f.jac_prototype,
             enter_callbacks(callback, Vector{T}, P))
_span(ts::Union{Tuple{Any,Any}, AbstractVector, Pair}) = (_float(ts[1]), _float(ts[2]))
_span(ts) = throw(ArgumentError("a time span is a pair of times, `(t0, t1)`"))
_float(x) = x isa Floatable ? Float64(x) : throw(ArgumentError("a real number is needed, no value of another type"))

# The function partially evaluated on the parameters (W-63) at the problem's bound, which has no parameter for the
# parameters' type, in the form it was given: a wrapper wraps the partially evaluated function, so the solver is
# compiled for it; a box's function is boxed again at the core's trait, one type for every function; a plain
# function (a record's) is boxed. The problem's state may be of another number than the `u0` given (`_state`), so the user's
# function is asked at the signatures the solver calls it by
_entered(k::Compiled, jk::J, u::Vector{T}, ts, p::P, sys, mm, jp, cbs) where {T <: StateNumber,P,J} =
    _problem(Compiled(PartialFn(unwrap(k)::Callable{RHSSig{P,T},Nothing}, p)), jk, u, ts, p, sys, mm, jp, cbs)
_entered(k::Callable, jk::J, u::Vector, ts, p, sys, mm, jp, cbs) where {J} = _boxed(_unboxed(k), jk, u, ts, p, sys, mm, jp, cbs)
# with the Jacobian by duals (a `Float64` state, no Jacobian given) the one function is seen at the duals too, so the box is at
# both signatures (traits §7.7, §9)
_boxed(f, jk::CoreNoJacobian, u::Vector{Float64}, ts, p::P, sys, mm, jp, cbs) where {P} =
    _problem(Dynamic{All{Callable{CoreRHSSig{Float64},Nothing}, Callable{CoreDualSig{DUAL_CHUNK},Nothing}}}(
                 _partial(All{Callable{RHSSig{P,Float64},Nothing}, Callable{DualSig{P,DUAL_CHUNK},Nothing}}, f, p)),
             jk, u, ts, p, sys, mm, jp, cbs)
_boxed(f, jk::J, u::Vector{T}, ts, p::P, sys, mm, jp, cbs) where {T <: StateNumber,P,J} =
    _problem(Dynamic{Callable{CoreRHSSig{T},Nothing}}(_partial(Callable{RHSSig{P,T},Nothing}, f, p)), jk, u, ts, p, sys, mm, jp, cbs)
# a given Jacobian at the core's signature, in its form; without one, the library's `core_no_jacobian`
_core_jacobian(::Nothing, p, u::Vector) = core_no_jacobian
_core_jacobian(k::Compiled, p::P, u::Vector{T}) where {T <: StateNumber,P} = Compiled(PartialFn(unwrap(k)::Callable{JacSig{P,T},Nothing}, p))
_core_jacobian(k::Callable, p, u::Vector) = _jacobian_box(_unboxed(k), p, u)
_jacobian_box(f, p::P, ::Vector{T}) where {T <: StateNumber,P} =
    Dynamic{Callable{CoreJacSig{T},Nothing}}(_partial(Callable{JacSig{P,T},Nothing}, f, p))
# The function asked at the signatures `S`, in a method of its own type: a build knows the functions a box can hold, each one's type, and
# no type under two signatures (finding 922)
_partial(::Type{S}, f::F, p::P) where {S,F,P} = PartialFn(f::S, p)
# (what a kept form holds, at no type: the method it goes to asks for the signature)
_unboxed(k) = k isa Union{Dynamic,Compiled} ? unwrap(k) : k
_by_duals(::Vector{Float64}, ::CoreNoJacobian) = true
_by_duals(::Vector, jk) = false
# the problem, from its functions as it keeps them: their types are its own, so each has a type variable (Julia compiles no
# method for a function that is only passed on)
_problem(r::F, jk::J, u0::Vector{T}, tspan::Tuple{Float64,Float64}, p::P,
         @nospecialize(sys), @nospecialize(mm), @nospecialize(jp), cbs::EnteredCallbacks{Vector{T},Float64,P}) where {T <: StateNumber,P,F,J} =
    ODEProblem{T,P,F,J}(r, u0, tspan, p, jk, _by_duals(u0, jk), sys, _names(sys), mm, _is_identity(mm), jp, cbs)

# The state as the problem keeps it: a state number's own type (`Float32` stays `Float32`), `Float64` for any other real
# number; and the parameters' dual type, as SciML promotes `u0` for a gradient in `p`
function _state(u0::AbstractVector{T}, p) where {T <: StateNumber}
    u = Vector{T}(undef, length(u0))
    for i in 1:length(u0)
        u[i] = u0[firstindex(u0) + i - 1]
    end
    return _promoted(u, p)
end
function _state(u0::AbstractVector, p)
    u = Vector{Float64}(undef, length(u0))
    for i in 1:length(u0)
        u[i] = _float(u0[firstindex(u0) + i - 1])
    end
    return _promoted(u, p)
end
_state(u0::AbstractVector) = _state(u0, nothing)
_promoted(u::Vector{Float64}, p::AbstractArray{D}) where {D <: DualNumber} = Vector{D}(u)
_promoted(u::Vector, p) = u


"""
    remake(prob::ODEProblem; u0 = prob.u0, tspan = prob.tspan, p = prob.p, callback)

SciML's `remake`: a problem like `prob` with the fields given changed. The user's functions are taken back from
the problem in the forms it keeps them (a wrapped function stays wrapped) and entered again at the new problem's
types, partially evaluated on the new parameters; the system object, the mass matrix, the Jacobian prototype and
(unless `callback` is given) the callbacks are kept. The state takes the parameters' dual type, as in
`ODEProblem`.
"""
remake(prob::ODEProblem; u0::AbstractVector = prob.u0, tspan = prob.tspan, p = prob.p, callback = prob.callbacks) =
    _remade(prob, _state(u0, p), _span(tspan), p, callback)
function _remade(prob::ODEProblem, u::Vector{T}, ts::Tuple{Float64,Float64}, p::P, callback) where {T <: StateNumber,P}
    k = getfield(prob, :f); kj = getfield(prob, :jac)     # the fields as stored, not as a bound views them
    jk = kj isa CoreNoJacobian ? kj : _core_jacobian(_users(kj), p, u)
    return _entered(_users(k), jk, u, ts, p, prob.sys, prob.mass_matrix, prob.jac_prototype, enter_callbacks(callback, Vector{T}, P))
end
# a user's function back from the partially evaluated form the problem keeps: a wrapped function stays wrapped
_users(k::Compiled) = Compiled((unwrap(k)::PartialFn).f::Callable)
_users(k::Callable) = (_given(k)::PartialFn).f::Callable
"Whether a problem was given a Jacobian (its kept Jacobian is not the library's `core_no_jacobian`)."
_jac_given(::ODEProblem{T,P,F,J}) where {T,P,F,J} = J !== CoreNoJacobian
