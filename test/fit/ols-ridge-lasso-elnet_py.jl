# Julia code to generate the python test data in test/fit/ols-ridge-lasso-elnet.toml

# PyCall needs to be added to the test environment, and built with a python that has
# scikit-learn

using MLJLinearModels
using PyCall
using StableRNGs
using TOML
const SKLEARN_LM = pyimport("sklearn.linear_model")

include(joinpath(@__DIR__, "..", "testutils.jl"))

n, p = 500, 100
((X, y, θ), (X1, y1, θ1)) = generate_continuous(n, p;  seed=512, sparse=0.1)

# Lasso
λ  = 50
lr_sk = SKLEARN_LM.Lasso(alpha=λ/n, random_state=156123)
lr_sk.fit(X, y1)
θ1_sk_lasso = vcat(lr_sk.coef_[:], lr_sk.intercept_)

# ElasticNet
ρ = 0.3
α = 0.1
enr_sk = SKLEARN_LM.ElasticNet(alpha=α, l1_ratio=ρ, random_state=5515)
enr_sk.fit(X, y1)
θ_sk_elnet = vcat(enr_sk.coef_[:], enr_sk.intercept_)

write_to_TOML(
    joinpath(@__DIR__, "ols-ridge-lasso-elnet.toml"),
    (; θ1_sk_lasso, θ_sk_elnet),
)
