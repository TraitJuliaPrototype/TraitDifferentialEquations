"""
    TraitArrayTools

A trajectory as code over solutions sees it (SciML's move 5): a stand-in for RecursiveArrayTools, the
package below SciMLBase that holds `DiffEqArray` and what plotting reads from a solution. `Trajectory{U, T}`
is the trait; `DiffEqArray` conforms here, a solver's solution where its type is defined. Code over
trajectories (`plotpoints`) is written once against the trait, so it is compiled per state and time type,
whatever produced the trajectory. A plotting package needs this package, not the solvers.
"""
module TraitArrayTools
using TraitWorld
@enforce_fully_typed @trait_module check = bounds
export Trajectory, times, state, at, DiffEqArray, plotpoints, linear_at, component, Interpolable
"""
    Interpolable

A number whose states a trajectory can read between: the sum and the product of two of them, and a weight at its own
type. Julia's floating-point numbers are; a package that solves at a number of its own declares it.
"""
@trait Interpolable begin
    Base.:+(a::Interpolable, b::Self)::Self
    Base.:*(a::Interpolable, b::Self)::Self
    Base.convert(::Type{Self}, w::Float64)::Self
end
# Base's numbers have these operations as `FloatLike`s too: the joint methods at a box or a wrapper known by both (traits §6.3)
for K in (Dynamic, Compiled)
    @eval Base.:+(a::$K{<:All{FloatLike, Interpolable}}, b::Float64) = unwrap(a) + b
    @eval Base.:*(a::$K{<:All{FloatLike, Interpolable}}, b::Float64) = unwrap(a) * b
end
@implement Interpolable Float16
@implement Interpolable Float32
@implement Interpolable Float64
@implement Interpolable BigFloat

"""
    Trajectory{U, T}

The saved times, the state at the `k`-th of them, and the state at any time in the span (`at`). The key is
the state type `U` and the time type `T`, never the model or the solver.
"""
@trait Trajectory{U, T} begin
    times(s::Trajectory{U, T})::Vector{T}
    state(s::Trajectory{U, T}, k::Int)::U
    at(s::Trajectory{U, T}, τ::T)::U
end

"""
    component(s::Trajectory, i) -> Vector

Component `i` of the state at each saved time: `sol[i, :]`. Written against the trait, so compiled once per state
type, for every solver and model.
"""
(component(s::Trajectory{U,T}, i::Int)::Vector{E}) where {E,U <: Indexable{E},T} = E[state(s, k)[i] for k in eachindex(times(s))]

"""
    linear_at(ts, us, τ)

The state at `τ`, linear between the saved states `us` at the times `ts`; `DomainError` outside them. At a
saved time, the first state saved there (at an event's time, the state before the event: SciML's left
continuity). At the state's element type: a `Float32` state stays `Float32`. For trajectories that keep no
interpolant.
"""
function linear_at(ts::Vector{Float64}, us::Vector{Vector{E}}, τ::Float64)::Vector{E} where {E <: Interpolable}
    (isempty(ts) || τ < ts[1] || τ > ts[end]) &&
        throw(DomainError(τ, "outside the saved times $(isempty(ts) ? "(none)" : (ts[1], ts[end]))"))
    k = searchsortedfirst(ts, τ)
    ts[k] == τ && return copy(us[k])
    θ = (τ - ts[k-1]) / (ts[k] - ts[k-1])
    w0, w1 = convert(E, 1.0 - θ), convert(E, θ)
    a, b = us[k-1], us[k]
    return E[w0 * a[i] + w1 * b[i] for i in eachindex(a, b)]
end

"""
    DiffEqArray(u, t)

RecursiveArrayTools' record of states `u[k]` at times `t[k]`: a trajectory from anywhere (a measurement, a
simulation of another library), interpolated linearly. `A(τ)` is `at(A, τ)`.
"""
struct DiffEqArray{E <: Interpolable}
    u::Vector{Vector{E}}
    t::Vector{Float64}
    function DiffEqArray{E}(u::Vector{Vector{E}}, t::Vector{Float64}) where {E <: Interpolable}
        length(u) == length(t) || throw(DimensionMismatch("$(length(u)) states, $(length(t)) times"))
        issorted(t) || throw(ArgumentError("the times are not sorted"))
        return new{E}(u, t)
    end
end
# states and times from anywhere, copied by place: an `AbstractVector` says its length and its items
function DiffEqArray(u::AbstractVector{<:AbstractVector{E}}, t::AbstractVector{<:Floatable}) where {E <: Interpolable}
    us = Vector{Vector{E}}(undef, length(u))
    for k in 1:length(u)
        x = u[firstindex(u) + k - 1]
        v = Vector{E}(undef, length(x))
        for i in 1:length(x)
            v[i] = x[firstindex(x) + i - 1]
        end
        us[k] = v
    end
    return DiffEqArray{E}(us, _floats(t))
end
# any other real numbers (whole ones are measured states too): read between at `Float64`
function DiffEqArray(u::AbstractVector{<:AbstractVector}, t::AbstractVector{<:Floatable})
    us = Vector{Vector{Float64}}(undef, length(u))
    for k in 1:length(u)
        us[k] = _floats(u[firstindex(u) + k - 1])
    end
    return DiffEqArray{Float64}(us, _floats(t))
end
function _floats(x::AbstractVector)
    v = Vector{Float64}(undef, length(x))
    for i in 1:length(x)
        v[i] = _float(x[firstindex(x) + i - 1])
    end
    return v
end
_float(x) = x isa Floatable ? Float64(x) : throw(ArgumentError("a real number is needed, no value of another type"))
@implement Trajectory{Vector{E},Float64} DiffEqArray{E} where {E <: Interpolable} begin
    times(s) = s.t
    state(s, k) = s.u[k]
    at(s, τ) = linear_at(s.t, s.u, τ)
end
(s::DiffEqArray)(τ::Float64) = at(s, τ)      # (time at `Float64`, as the core's API)
# the sugar, by the owner of the type: `A[i, :]`, `A[i, k]`, `A[:, k]`, a state's component first, then the time
Base.getindex(s::DiffEqArray, i::Int, ::Colon) = component(s, i)
Base.getindex(s::DiffEqArray, i::Int, k::Int) = s.u[k][i]
Base.getindex(s::DiffEqArray, ::Colon, k::Int) = copy(s.u[k])
Base.length(s::DiffEqArray) = length(s.t)

"""
    plotpoints(s::Trajectory, i) -> Matrix{Float64}

The points `(t, u[i])` of a trajectory at its saved times, an n × 2 matrix, as plotting libraries take a
line's points (TraitMakie's `Positions`, `lines(points)`). Written against the trait: compiled once per state
and time type, for every solver and model; once for a `Dynamic` trajectory.
"""
function plotpoints(s::Trajectory{U,Float64}, i::Int) where {E <: Floatable,U <: Indexable{E}}
    ts = times(s)
    n = length(ts)
    out = Matrix{Float64}(undef, n, 2)
    for k in 1:n
        out[k, 1] = ts[k]
        out[k, 2] = Float64(state(s, k)[i])
    end
    return out
end
end
