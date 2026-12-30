# Julia code to generate the python test data in test/fit/logistic-multinomial.toml

# PyCall needs to be added to the test environment, and built with a python that has
# scikit-learn

using MLJLinearModels
using PyCall
using StableRNGs
using TOML
const SKLEARN_LM = pyimport("sklearn.linear_model")

include(joinpath(@__DIR__, "..", "testutils.jl"))

# Logreg
n, p = 500, 5
((X, y, θ), (X1, y1, θ1)) = generate_binary(n, p; seed=52661)
λ = 5.0
lr_sk_ncg = SKLEARN_LM.LogisticRegression(
                C=1.0/λ, solver="newton-cg", random_state=155151)
lr_sk_ncg.fit(X, y1)
θ1_sk_logreg_ncg = vcat(lr_sk_ncg.coef_[:], lr_sk_ncg.intercept_)
lr_sk_lbfgs = SKLEARN_LM.LogisticRegression(
                C=1.0/λ, solver="lbfgs", random_state=155151)
lr_sk_lbfgs.fit(X, y1)
θ1_sk_logreg_lbfgs = vcat(lr_sk_lbfgs.coef_[:], lr_sk_lbfgs.intercept_)

# Multinomial
n, p, c = 500, 5, 4
((X, y, θ), (X1, y1, θ1)) = generate_multiclass(n, p, c; seed=525)
λ = 5.0
lr_sk_ncg = SKLEARN_LM.LogisticRegression(
                C=1.0/λ, solver="newton-cg", random_state=551551)
lr_sk_ncg.fit(X, y1)
θ1_sk_multinomial_ncg = vec(vcat(lr_sk_ncg.coef_', lr_sk_ncg.intercept_'))
lr_sk_lbfgs = SKLEARN_LM.LogisticRegression(
                C=1.0/λ, solver="lbfgs", random_state=551551)
lr_sk_lbfgs.fit(X, y1)
θ1_sk_multinomial_lbfgs = vec(vcat(lr_sk_lbfgs.coef_', lr_sk_lbfgs.intercept_'))

# Logreg/EN
n, p = 500, 100
(_, (X, y, θ)) = generate_binary(n, p;  seed=52551, sparse=0.1)
ρ = 0.8
α = 0.03
γ = α * ρ * n
enlr_sk = SKLEARN_LM.LogisticRegression(
            penalty="elasticnet", C=1.0/γ, l1_ratio=1, solver="saga",
            random_state=6618)
enlr_sk.fit(X, y)
θ_sk_logreg_l1 = vcat(enlr_sk.coef_[:], enlr_sk.intercept_)

# Multin/EN
n, p, c = 1000, 100, 3
(_, (X, y, θ)) = generate_multiclass(n, p, c;  seed=33, sparse=0.1)
γ = 50
enmnr_sk = SKLEARN_LM.LogisticRegression(
    penalty="elasticnet",
    C=1.0/γ,
    l1_ratio=1,
    solver="saga",
    random_state=1616,
)
enmnr_sk.fit(X, y)
θ_sk_multinomial_l1 = enmnr_sk.coef_'[:]

write_to_TOML(
    joinpath(@__DIR__, "logistic-multinomial.toml"),
    (; θ1_sk_logreg_ncg, θ1_sk_logreg_lbfgs, θ1_sk_multinomial_ncg,
       θ1_sk_multinomial_lbfgs, θ_sk_logreg_l1, θ_sk_multinomial_l1),
)
