# Run with julia --startup-file=no QMC.rs/tests/r4c_reference.jl.
# Pinned source excerpts, no package resolution or network access.
root = ENV["QMC_REFERENCE_ROOT"]
function excerpt(file, lines)
    include_string(Main, join(readlines(joinpath(root, file))[lines], "\n"), file)
end
# Stand-in for Parameters.@unpack on NamedTuples.
macro unpack(expr)
    fields, p = expr.args
    esc(Expr(:block, [:($key = $p.$key) for key in fields.args]...))
end
excerpt("ElectronGas.jl/src/convention.jl", 13:13)
excerpt("ElectronGas.jl/src/polarization.jl", 21:46)
excerpt("ElectronGas.jl/src/polarization.jl", 368:417)
excerpt("ElectronGas.jl/src/selfenergy.jl", 10:35)
for beta in (2., 8., 32.)
    p = (me=0.5, kF=1., μ=1., β=beta, Λs=0., ga=0., dim=3, e0=1.)
    for (q,n) in ((0.5,0),(2.,0),(3.,0),(1.,1))
        # Composite Simpson on either side of q/2 with cubic coordinates.
        function radial(u)
            u == 0 && return 0.
            sum(_ΠT3d_integrand(q/2 + w*u^3,q,2π*n/beta,p)*3abs(w)*u^2 for w in (-q/2,20-q/2))
        end
        N = 16384
        integral = (radial(1.) + sum((iseven(i) ? 2 : 4)*radial(i/N) for i in 1:N-1))/(3N)
        println((beta,q,n,Polarization0_3dZeroTemp(q,n,p),integral,Fock0_3dZeroTemp(q,p)))
    end
end

# FeynmanDiagram.jl eval.jl, only the fields used by apply.
struct Sum end
struct Prod end
struct FeynmanGraph{F,W}
    weight::W
end
excerpt("FeynmanDiagram.jl/src/computational_graph/eval.jl", 8:9)
graph(x) = FeynmanGraph{Float64,Float64}(x)
# Order two, three internal lines and two interactions.
w = apply(Prod, graph.([2.,3.,5.,7.,11.]), ones(5))
println((w,apply(Sum,graph.([w,w,w]),ones(3))))

# Independent star ED for the soft band, including a detuned quench.
using LinearAlgebra
BLAS.set_num_threads(1)
function star(M, cutoff, epsilon, T)
    dw = 2cutoff/M
    energy = ((1:M) .- (M+1)/2) .* dw
    v = [sqrt(dw/(2π*(1+exp(e-1.5))*(1+exp(-e-1.5)))) for e in energy]
    H = [epsilon v'; v Diagonal(energy)]
    E,U = eigen(Symmetric(H))
    occupations = [0.; 1 ./ (1 .+ exp.(energy ./ T))]
    for t in (1.,5.,10.,20.,40.)
        a = U * (cis.(-t .* E) .* U[1,:])
        println((M,cutoff,epsilon,T,t,-im*a[1],dot(abs2.(a),occupations)))
    end
end
star(512,20.,0.,1.)
star(1024,24.,0.,1.)
star(1024,24.,0.7,0.25)
