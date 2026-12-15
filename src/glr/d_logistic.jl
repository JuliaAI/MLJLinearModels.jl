# ------------------------------- #
#  -- Logistic Regression (L2) -- #
# ------------------------------- #
# ->  f(θ)  = -∑logσ(yXθ) + λ|θ|₂²/2
# -> ∇f(θ)  =  X'(y(w-1)) + λθ
# -> ∇²f(θ) =  X' Diag(w(1-w)) X + λI
# NOTE:
# * w = σ(yXθ)
# * yᵢ ∈ {±1} so that y² = 1
# * -σ(-x) == (σ(x)-1)
# NOTE: https://github.com/JuliaAI/MLJLinearModels.jl/issues/104
# ---------------------------------------------------------

function fgh!(glr::GLR{LogisticLoss,<:L2R}, X, y, scratch)
    n, p = size(X)
    J    = objective(glr, n) # GLR objective (loss+penalty)
    λ    = get_penalty_scale(glr, n)
    if glr.fit_intercept
        (f, g, H, θ) -> begin
            Xθ = scratch.n
            apply_X!(Xθ, X, θ)                       # -- Xθ = apply_X(X, θ)
            # precompute σ(yXθ)
            w    = scratch.n2
            w   .= σ.(Xθ .* y)                       # -- w  = σ.(Xθ .* y)
            g === nothing || begin
                t  = scratch.n3
                t .= y .* w .- y                     # -- t = y .* (w .- 1.0)
                apply_Xt!(g, X, t)                   # -- g = X't
                g .+= λ .* θ
                glr.penalize_intercept || (g[end] -= λ * θ[end])
            end
            H === nothing || begin
                # NOTE: we could try to be clever to reduce the allocations for
                # ΛX but computing the full hessian allocates a lot anyway so
                # probably not really worth it
                t    = scratch.n3
                t   .= w .- w.^2                      # σ(yXθ)(1-σ(yXθ))
                a    = 1:p
                ΛX   = t .* X                         # !! big allocs
                mul!(view(H, a, a), X', ΛX)           # -- H[1:p,1:p] = X'ΛX
                ΛXt1   = view(scratch.p, a)
                ΛXt1 .*= 0
                @inbounds for i in a, j in 1:n
                    ΛXt1[i] += ΛX[j, i]               # -- (ΛX)'1
                end
                @inbounds for i in a
                    H[i, end] = H[end, i] = ΛXt1[i]   # -- H[:,p+1] = (ΛX)'1
                end
                H[end, end] = sum(t)                  # -- 1'Λ1'
                add_λI!(H, λ, glr.penalize_intercept) # -- H = -X'ΛX + λI
            end
            f === nothing || return J(y, Xθ, view_θ(glr, θ))
        end
    else
        # see comments above, same computations just no additional things for
        # fit_intercept
        (f, g, H, θ) -> begin
            Xθ = scratch.n
            apply_X!(Xθ, X, θ)
            w    = scratch.n2
            w   .= σ.(y .* Xθ)
            g === nothing || begin
                t  = scratch.n3
                t .= y .* w .- y
                apply_Xt!(g, X, t)
                g .+= λ .* θ
            end
            H === nothing || begin
                t  = scratch.n3
                t .= w .- w.^2
                mul!(H, X', t .* X)
                add_λI!(H, λ)
            end
            f === nothing || return J(y, Xθ, θ)
        end
    end
end

function Hv!(glr::GLR{LogisticLoss,<:L2R}, X, y, scratch)
    n, p = size(X)
    λ    = get_penalty_scale(glr, n)
    if glr.fit_intercept
        # H = [X 1]'Λ[X 1] + λ I
        # rows a 1:p = [X'ΛX + λI | X'Λ1]
        # row  e end = [1'ΛX      | sum(a)+λ]
        (Hv, θ, v) -> begin
            Xθ = scratch.n
            apply_X!(Xθ, X, θ)                       # -- Xθ = apply_X(X, θ)
            w   = scratch.n2
            w  .= σ.(Xθ .* y)                        # -- w  = σ.(Xθ .* y)
            w .-= w.^2                               # -- w  = w(1-w)
            # view on the first p rows
            a    = 1:p
            Hvₐ  = view(Hv, a)
            vₐ   = view(v,  a)
            XtΛ1 = view(scratch.p, 1:p)
            mul!(XtΛ1, X', w)                        # -- X'Λ1; O(np)
            vₑ   = v[end]
            # update for the first p rows -- (X'X + λI)v[1:p] + (X'1)v[end]
            Xvₐ  = scratch.n
            mul!(Xvₐ, X, vₐ)
            Xvₐ .*=  w                               # --  ΛXvₐ
            mul!(Hvₐ, X', Xvₐ)                       # -- (X'ΛX)vₐ
            Hvₐ .+= λ .* vₐ .+ XtΛ1 .* vₑ
            # update for the last row -- (X'1)'v + n v[end]
            Hv[end] = dot(XtΛ1, vₐ) +
                        (sum(w) + λ_if_penalize_intercept(glr, λ)) * vₑ
        end
    else
        (Hv, θ, v) -> begin
            Xθ = scratch.n
            apply_X!(Xθ, X, θ)
            w   = scratch.n2
            w  .= σ.(Xθ .* y)                # -- σ(yXθ)
            w .-= w.^2
            Xv  = scratch.n
            mul!(Xv, X, v)
            Xv .*= scratch.n2               # -- ΛXv
            mul!(Hv, X', Xv)                # -- X'ΛXv
            Hv .+= λ .* v
        end
    end
end

# ----------------------------------- #
#  -- L1/Elnet Logistic Regression -- #
# ----------------------------------- #
# ->  J(θ)  = f(θ) + r(θ)
# ->  f(θ)  = LL + λ|θ|₂²  // smooth (LL = LogisticLoss)
# ->  r(θ)  = γ|θ|₁        // non-smooth with prox
# -> ∇f(θ)  = ∇LL + λθ
# -> ∇²f(θ) = ∇²LL + λI
# -> prox_r = soft-thresh
# ---------------------------------------------------------

function smooth_fg!(glr::GLR{LogisticLoss,<:ENR}, X, y, scratch)
    smooth = get_smooth(glr)
    (g, θ) -> fgh!(smooth, X, y, scratch)(0.0, g, nothing, θ)
end

# ---------------------------------- #
#  -- Multinomial Regression (L2) -- #
# ---------------------------------- #
# ->  c is the number of classes, θ has dims p * c
# ->  P = X * θ
# -> Zᵢ = ∑ exp(Pᵢ)
# -> Λ  = Diagonal(-Z)
# ->  f(θ)   = ∑(log Zᵢ - P[i, y[i]]) +  λ|θ|₂²
# -> ∇f(θ)   = reshape(X'ΛM, c * p)
# -> ∇²f(θ)v = via R operator
# NOTE:
# * yᵢ ∈ {1, 2, ..., c}
# ---------------------------------------------------------

function fg!(glr::GLR{<:MultinomialLoss,<:L2R}, X, y, scratch)
    n, p = size(X)
    c    = getc(glr, y)
    λ    = get_penalty_scale(glr, n)
    (f, g, θ) -> begin
        P  = scratch.nc
        apply_X!(P, X, θ, c, scratch)                # O(npc) store n * c
        M  = scratch.nc2
        M .= exp.(P)                                 # O(npc) store n * c
        g === nothing || begin
            ΛM  = scratch.nc3
            ΛM .= M ./ sum(M, dims=2)                # O(nc)  store n * c
            Q   = scratch.nc4
            @inbounds for i = 1:n, j=1:c
                Q[i, j] = ifelse(y[i] == j, 1.0, 0.0)
            end
            ∑ΛM = sum(ΛM, dims=1)
            ∑Q  = sum(Q, dims=1)
            # Keep probabilities in nc3 for Hessian-vector products.
            R   = Q
            R  .= ΛM .- Q
            G   = scratch.pc
            if glr.fit_intercept
                mul!(view(G, 1:p, :), X', R)
                @inbounds for k in 1:c
                    G[end, k] = ∑ΛM[k] - ∑Q[k]
                end
            else
                mul!(G, X', R)
            end
            g  .= reshape(G, (p + Int(glr.fit_intercept)) * c)
            g .+= λ .* θ
            glr.fit_intercept &&
                (glr.penalize_intercept || (g[end] -= λ * θ[end]))
        end
        f === nothing || begin
            # we re-use pre-computations here, see also MultinomialLoss
            # ms = maximum(P, dims=2)
            # ss = sum(M ./ exp.(ms), dims=2)
            ms   = maximum(P, dims=2)
            ems  = scratch.n
            @inbounds for i in 1:n
                ems[i] = exp(ms[i])
            end
            ΛM  = scratch.nc2  # note that _NC is already linked to P
            ΛM .= M ./ ems
            ss  = sum(ΛM, dims=2)
            t   = 0.0
            @inbounds for i in eachindex(y)
                t += log(ss[i]) + ms[i] - P[i, y[i]]
            end
            return sum(t) + glr.penalty(view_θ(glr, θ))
        end
    end
end

function Hv!(glr::GLR{<:MultinomialLoss,<:L2R}, X, y, scratch)
    n, p = size(X)
    λ = get_penalty_scale(glr, n)
    c = getc(glr, y)
    function hv!(Hv, θ, v; reuse_probs=false)
        probs = scratch.nc3
        if !reuse_probs
            M = scratch.nc2
            apply_X!(M, X, θ, c, scratch)
            M .= exp.(M)
            probs .= M ./ sum!(scratch.n, M)
        end

        # The directional derivative of softmax is probs .* (Q .- E[Q]).
        Q, U = scratch.nc4, scratch.nc
        apply_X!(Q, X, v, c, scratch)
        U .= probs .* Q
        μ = sum!(scratch.n, U)
        U .= probs .* (Q .- μ)
        G = scratch.pc
        if glr.fit_intercept
            mul!(view(G, 1:p, :), X', U)
            sum!(view(G, p+1:p+1, :), U)
        else
            mul!(G, X', U)
        end
        Hv .= vec(G) .+ λ .* v
        glr.fit_intercept && (glr.penalize_intercept || (Hv[end] -= λ * v[end]))
    end
end

function fghvp!(glr::GLR{<:MultinomialLoss,<:L2R}, X, y, scratch)
    fg = fg!(glr, X, y, scratch)
    hv = Hv!(glr, X, y, scratch)
    # Krylov may request several products at the same point, mutate θ in place,
    # or evaluate only the loss at a trial point before rejecting it.
    last_θ = similar(vec(scratch.pc))
    valid = Ref(false)
    function evaluate!(f, g, Hv, θ, v)
        value = if f !== nothing || g !== nothing
            fg(f, g, θ)
        end
        if Hv !== nothing
            reuse = g !== nothing || (valid[] && θ == last_θ)
            hv(Hv, θ, v; reuse_probs=reuse)
        end
        if g !== nothing || Hv !== nothing
            copyto!(last_θ, θ)
            valid[] = true
        end
        return value
    end
end

# -------------------------------------- #
#  -- L1/Elnet Multinomial Regression -- #
# -------------------------------------- #
# ->  J(θ)  = f(θ) + r(θ)
# ->  f(θ)  = MN + λ|θ|₂²  // smooth (MN = MultinomialLoss)
# ->  r(θ)  = γ|θ|₁        // non-smooth with prox
# -> ∇f(θ)  = ∇MN + λθ
# -> ∇²f(θ) = ∇²MN + λI
# -> prox_r = soft-thresh
# ---------------------------------------------------------

function smooth_fg!(glr::GLR{<:MultinomialLoss,<:ENR}, X, y, scratch)
    smooth = get_smooth(glr)
    (g, θ) -> fg!(smooth, X, y, scratch)(0.0, g, θ)
end
