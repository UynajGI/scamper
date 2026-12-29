# Run with Julia stdlib and a checkout of Rimu.jl a4c1f1a7ba.
# Exercise upstream conversion of every signed spawn, independently of Rust.
using LinearAlgebra, Random, Statistics
include(joinpath(ARGS[1], "src", "DictVectors", "initiators.jl"))
const H = [i == j ? (i % 4 == 0 ? 4 : 0) :
           (i ÷ 3 == j ÷ 3 || i % 3 == j % 3 ? -1 : 0) for i=0:8, j=0:8]
const neighbors = [findall(==(-1), H[:,j]) for j=1:9]
function sweep(x, s, n, rule, rng)
    y = copy(x)
    for i in eachindex(x)
        death = 0.02 * (H[i,i] - s)
        @assert death <= 1 && x[i] >= 0
        for _ in 1:x[i]
            j = rand(rng, neighbors[i])
            spawn = to_initiator_value(rule, j, 1, (i, x[i]))
            if from_initiator_value(rule, spawn) == 1 && rand(rng) < 0.08
                y[j] += 1
            end
            y[i] -= floor(Int, death) + (rand(rng) < mod(death,1))
        end
    end
    @assert sum(y) > 0
    y, s - 4log(sum(y)/sum(x)) - 0.08log(sum(y)/n)
end
function pair(n, rule, seed)
    a, b = zeros(Int,9), zeros(Int,9)
    a[2] = b[2] = n
    sa = sb = 0.0
    ra, rb = Xoshiro(seed), Xoshiro(seed+1)
    totals = zeros(4)
    for k in 1:1200
        a, sa = sweep(a, sa, n, rule, ra)
        b, sb = sweep(b, sb, n, rule, rb)
        if k > 400
            totals[1] += dot(H[2,:], a+b)
            totals[2] += a[2]+b[2]
            totals[3] += dot(a,H,b)
            totals[4] += dot(a,b)
        end
    end
    totals
end
function estimate(x,y)
    r = sum(x)/sum(y)
    r, std(x-r*y)/sqrt(length(x))/mean(y)
end
# Optional full integer column update. Load verbatim definitions from the
# pinned checkout with dense storage and field unpacking as in R1c.
function source(path, lines)
    file = joinpath(ARGS[1], "src", path)
    Base.include_string(Main, join(readlines(file)[lines], "\n"), file)
end
abstract type SpawningStrategy end
abstract type StochasticStyle{T} end
abstract type PostStepStrategy end
abstract type ShiftStrategy end
source("StochasticStyles/spawning.jl", 1:93)
source("StochasticStyles/spawning.jl", 210:227)
source("StochasticStyles/styles.jl", 29:30)
source("StochasticStyles/styles.jl", 39:43)
source("strategies_and_params/poststepstrategy.jl", 82:88)
source("strategies_and_params/poststepstrategy.jl", 116:121)
source("strategies_and_params/shiftstrategy.jl", 173:184)
macro unpack(ex)
    esc(:((shift, pnorm, time_step) = (sp.shift, sp.pnorm, sp.time_step)))
end
macro pack!(ex)
    esc(:((sp.shift, sp.pnorm) = (shift, pnorm)))
end
source("strategies_and_params/shiftstrategy.jl", 189:196)
mutable struct Parameters
    shift::Float64
    pnorm::Int
    time_step::Float64
end
starting_address(c) = c.i
diagonal_element(c) = c.diag
random_offdiagonal(c) = (rand(neighbors[c.i]),0.25,0.02)
function deposit!(w,j,val,parent)
    c,n = parent
    w[j] += from_initiator_value(c.rule,to_initiator_value(c.rule,j,val,(c.i,n)))
end
function trajectory(n,rule,seed)
    Random.seed!(seed)
    v = zeros(Int,9)
    v[2] = n
    p = ProjectedEnergy(:den,:num,H,v/n,H[:,2])
    s = DoubleLogUpdate(target_walkers=n)
    sp = Parameters(0.,n,0.02)
    samples = zeros(Int,9,800)
    totals = zeros(2)
    for k in 1:1200
        w = zeros(Int,9)
        for i in eachindex(v)
            v[i] == 0 && continue
            col = (;i,rule,diag=1+0.02*(sp.shift-H[i,i]))
            apply_column!(IsStochasticInteger(),w,col,v[i])
        end
        v = w
        update_shift_parameters!(s,sp,sum(abs,v))
        if k>400
            den,num = post_step_action(p,(;v),nothing)
            totals .+= (last(num), last(den))
            samples[:,k-400] = v
        end
    end
    samples,totals
end
function columns(n,rule,seed)
    a,x = trajectory(n,rule,seed)
    b,y = trajectory(n,rule,seed+1)
    [x+y; dot(a,H*b); dot(a,b)]
end
println("ED ", eigmin(Symmetric(H)))
for engine in (pair,columns), t in (3,0), n in (12,24,64,256)
    println(engine)
    data = hcat([engine(n,SimpleInitiator(t),2000+2i) for i in 1:64]...)
    println((t,n), " projected ", estimate(data[1,:],data[2,:]), " overlap ", estimate(data[3,:],data[4,:]))
end
