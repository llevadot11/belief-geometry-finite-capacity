# Theory: why memory is set by precision and contraction

This note makes precise the mechanism behind the extension: **how many past tokens a representation of the belief "remembers" is forced by two numbers — how precise the representation is, and how fast the process forgets.** The statements hold for *any* representation (trained or not), which explains why untrained networks show the same dependence on the contraction rate. Every result below is checked numerically in `tests/test_theory_propositions.py` (Lemma 1 also in `tests/test_geometry.py`).

## Setting

Let $T^{(a)}$, $a \in \{1,\dots,V\}$, be the labelled transition matrices of an edge-emitting HMM with $n$ hidden states, all **strictly positive**, and let the context $X_1,\dots,X_L$ be drawn from the stationary process (initial distribution $\pi$ in the interior of the simplex $\Delta$). For Mess3, $T^{(a)} = M D_a$ with $M_{ij} = y$ if $i=j$ and $x$ otherwise, $y = 1-2x$, and $D_a = \mathrm{diag}\big(\alpha\,\mathbf 1_{\{a\}} + \beta\,\mathbf 1_{\{a\}^c}\big)$ with $\beta = (1-\alpha)/2$; strict positivity holds iff $0 < x < \tfrac12$ and $0 < \alpha < 1$. Strict positivity and $\pi$ in the interior imply that every context has positive probability, so all conditional expectations below are finite weighted averages.

The Bayesian update for token $a$ is the projective map

$$f_a(\eta) = \frac{\eta T^{(a)}}{\eta T^{(a)} \mathbf 1}, \qquad \eta \in \Delta,$$

and the belief after the context is $b = f_{X_L} \circ \dots \circ f_{X_1}(\pi)$.

**Lags.** Let $\mathcal G_j = \sigma(X_{L-j+1},\dots,X_L)$ be the information in the last $j$ tokens ($\mathcal G_0$ trivial, $\mathcal G_L$ everything). These σ-algebras are nested, $\mathcal G_0 \subset \mathcal G_1 \subset \dots \subset \mathcal G_L$, and $b$ is $\mathcal G_L$-measurable.

**Representations.** A representation is any square-integrable $\mathcal G_L$-measurable $\hat b \in \mathbb R^n$ — for us, the affine read-out of a residual-stream vector — with error $e = \hat b - b$.

For a square-integrable vector $v$, write $m_j(v) = \mathbb E[v \mid \mathcal G_j]$ (a Doob martingale in $j$) and define, for $j = 0,\dots,L-1$,

$$D_j = m_{j+1}(b) - m_j(b), \qquad E_j = m_{j+1}(e) - m_j(e),$$

$$s_j = \mathbb E\|D_j\|^2 \;\;(\text{signal at lag } j), \qquad \delta_j = \mathbb E\|E_j\|^2 \;\;(\text{error at lag } j), \qquad F_j = 1 - \delta_j / s_j \;\;(\text{fidelity}).$$

Lag $j = 0$ is the most recent token: $D_j$ is what $X_{L-j}$ adds to the belief once $X_{L-j+1},\dots,X_L$ are known. Fidelity is defined where $s_j > 0$.

## Lemma 1 (exact orthogonal decomposition)

$$\mathbb E\|b - \mathbb E b\|^2 = \sum_{j=0}^{L-1} s_j, \qquad \mathbb E\|e\|^2 = \|\mathbb E e\|^2 + \sum_{j=0}^{L-1} \delta_j .$$

*Proof.* Since $m_0(b) = \mathbb E b$ and $m_L(b) = b$, the sum telescopes: $b - \mathbb E b = \sum_j D_j$. For $i < j$, $D_i$ is $\mathcal G_{i+1}$-measurable and $\mathcal G_{i+1} \subset \mathcal G_j$, so by the tower property $\mathbb E[D_j \mid \mathcal G_{i+1}] = m_{i+1}(b) - m_{i+1}(b) = 0$. Hence $\mathbb E\langle D_i, D_j\rangle = \mathbb E\langle D_i, \mathbb E[D_j \mid \mathcal G_{i+1}]\rangle = 0$ and the cross terms vanish. The same argument applies to $e$, with $e = \mathbb E e + \sum_j E_j$ and $\mathbb E\langle \mathbb E e, E_j\rangle = \langle \mathbb E e, \mathbb E E_j\rangle = 0$. $\square$

## Proposition 2 (precision forces memory)

If $\mathbb E\|e\|^2 \le \epsilon^2$ with $\epsilon > 0$, then $F_j \ge \tfrac12$ for every lag $j$ with $s_j \ge 2\epsilon^2$.

Consequently, such a representation resolves (with fidelity at least ½) every lag $j < J(\epsilon)$, where

$$J(\epsilon) = \min\{\, j : s_j < 2\epsilon^2 \,\} \qquad (\min\emptyset = L).$$

If the $s_j$ are non-increasing, these are exactly the lags the proposition guarantees.

*Proof.* By Lemma 1, $\delta_j \le \sum_i \delta_i \le \mathbb E\|e\|^2 \le \epsilon^2$, so $F_j = 1 - \delta_j/s_j \ge 1 - \epsilon^2/s_j \ge \tfrac12$. $\square$

**Remark (where the $1/|\log\rho|$ form comes from).** If the signals decay exactly geometrically, $s_j = C^2 \rho^{2j}$, and $\sqrt2\,\epsilon < C$, then $C^2\rho^{2j} < 2\epsilon^2 \iff j > \log(\sqrt2\,\epsilon/C)/\log\rho$, so

$$J(\epsilon) = \left\lfloor \frac{\log\!\big(\sqrt2\,\epsilon/C\big)}{\log \rho} \right\rfloor + 1,$$

which grows like $1/|\log\rho|$ at fixed relative precision $\epsilon/C$. (Numerically, $s_j$ is strictly decreasing for $j \le 5$ in all seven processes we study, with roughly constant ratios $s_{j+1}/s_j$ except at $x=0.05,\ \alpha=0.85$, where they oscillate between 0.16 and 0.42.) The guarantee is a *lower* bound: a representation may resolve more lags than it is forced to.

## Proposition 3 (the process forgets geometrically)

Let $\Phi = \min_a \min_{i,j,k,l} \dfrac{T^{(a)}_{ik} T^{(a)}_{jl}}{T^{(a)}_{il} T^{(a)}_{jk}} \in (0,1]$, $\Delta_H = \log(1/\Phi)$ and $\tau = \dfrac{1-\sqrt\Phi}{1+\sqrt\Phi} = \tanh(\Delta_H/4) < 1$. Then for every $j \ge 1$

$$s_j \;\le\; \big(e^{\tau^{j-1}\Delta_H} - 1\big)^2 \;\le\; K\,\tau^{2(j-1)}, \qquad K = \Delta_H^2\, e^{2\Delta_H}.$$

*Proof.* We use four facts.

1. *(Hilbert metric controls the $\ell^1$ distance.)* For $u, v$ in the interior of $\Delta$, let $M = \max_i u_i/v_i$, $m = \min_i u_i/v_i$ and $d_H(u,v) = \log(M/m)$. Since $\sum u_i = \sum v_i = 1$, we have $m \le 1 \le M$, so
   $$\|u - v\|_2 \le \|u-v\|_1 = \sum_i v_i\,\Big|\tfrac{u_i}{v_i} - 1\Big| \le M - m = m\Big(\tfrac Mm - 1\Big) \le e^{d_H(u,v)} - 1.$$
2. *(Birkhoff.)* For a strictly positive matrix $A$, the projective diameter of $\{\eta A/\eta A\mathbf 1\}$ is $\log(1/\varphi(A))$, where $\varphi(A)$ is the minimal cross-ratio, and $\eta \mapsto \eta A/\eta A\mathbf 1$ contracts $d_H$ by the factor $\tanh(\log(1/\varphi(A))/4)$. Hence every $f_a(\Delta)$ has Hilbert diameter at most $\Delta_H$, and every $f_a$ is a $\tau$-contraction of $d_H$.
3. *(Cylinders.)* Fix the last $j$ tokens $w = (a_{L-j+1},\dots,a_L)$. Every context ending in $w$ has belief in
   $$C_w = f_{a_L} \circ \dots \circ f_{a_{L-j+1}}(\Delta).$$
   The innermost image has Hilbert diameter $\le \Delta_H$ and each of the remaining $j-1$ maps contracts by $\tau$, so $\mathrm{diam}_H(C_w) \le \tau^{j-1}\Delta_H$. By fact 1, $\mathrm{diam}_2(C_w) \le e^{\tau^{j-1}\Delta_H} - 1$.
4. *(Convexity.)* A projective map with positive denominator sends segments to segments, so each $f_a$ maps convex sets to convex sets and $C_w$ is convex.

On the event $\{\text{last } j \text{ tokens} = w\}$ (which has positive probability), $m_j(b)$ is an average of beliefs in $C_w$, so by fact 4 it lies in $C_w$ ($C_w$ is compact and convex). Likewise $m_{j+1}(b)$ lies in $C_{w'} \subset C_w$, where $w'$ extends $w$ by one older token. Therefore $\|D_j\| \le \mathrm{diam}_2(C_w) \le e^{\tau^{j-1}\Delta_H} - 1$. Squaring, taking expectations, and using $e^x - 1 \le x e^x$ for $0 \le x \le \Delta_H$ gives the claim. (Trivially, $s_0 \le \mathrm{diam}_2(\Delta)^2 = 2$.) $\square$

For Mess3 the cross-ratios of $M D_a$ equal those of $M$, whose extreme values are $(y/x)^{\pm 2}$, so $\tau = |y - x|/(y + x) = |1 - 3x|/(1 - x)$ — independent of $\alpha$, and $0$ at $x = \tfrac13$, where $M$ has rank one and the process is i.i.d. The constant $K$ is large (about $3.5\cdot10^{6}$ at $x = 0.05$), so the bound is informative only asymptotically.

## Corollary 4 (short memory suffices for precision)

The best representation that sees only the last $k \ge 1$ tokens is $m_k(b)$, with error

$$\mathbb E\|b - m_k(b)\|^2 = \sum_{j \ge k} s_j \le \frac{K\,\tau^{2(k-1)}}{1 - \tau^2}.$$

So (for $\tau > 0$; if $\tau = 0$ the process is i.i.d. and $s_j = 0$ for $j \ge 1$) precision $\epsilon$ is achieved as soon as $k \ge 1 + \log\!\big(\epsilon\sqrt{(1-\tau^2)/K}\big)/\log\tau$, i.e. with memory $k = \log\epsilon/\log\tau + O(1)$. *Proof:* $m_k(b)$ is the $L^2$-projection of $b$ onto $\mathcal G_k$-measurable functions; Lemma 1 applied to $b - m_k(b) = \sum_{j \ge k} D_j$, then Proposition 3 and a geometric series. $\square$

## What this explains, and what it does not

* **Necessity and sufficiency.** Proposition 2 says a precision-$\epsilon$ representation *must* resolve the lags whose signal exceeds $2\epsilon^2$. Corollary 4 says remembering about $\log\epsilon/\log\tau$ tokens is *enough*. In both directions, memory is "log precision over log contraction" — but with different rates: the empirical signal decay $\rho$ for necessity, and the provable worst-case $\tau$ for sufficiency.
* **Why untrained networks show the same dependence.** Proposition 2 holds for every representation. What distinguishes trained from untrained networks is only $\epsilon$: training lowers it, but unevenly. The measured RMS error drops by a median 2.8× (range 0.45–7.7×); for the fastest-forgetting process ($\rho \approx 0.11$), whose belief is nearly a function of the last token, trained and untrained errors are comparable. The fitted law's implied $\epsilon/C$ drops 4–8×, which buys $\approx \log(\text{ratio})/|\log\rho|$ extra lags.
* **Empirical check.** In all 112 representations of the sweep (56 trained and 56 untrained, 7 processes with $\rho \in [0.11, 0.73]$), every lag with $s_j \ge 2\,\mathbb E\|e\|^2$ has fidelity ≥ ½. Since the decompositions are computed exactly, this is a consistency check (it cannot fail), not empirical evidence. The informative quantity is the gap: the number of resolved lags exceeds $J(\epsilon)$ by about 1.7–1.8 on average (max 5). Fitting one-parameter laws to the measured memory, $1/|\log\rho|$ fits best for trained networks at all four widths, but $1/(1-\rho)$ fits best for untrained ones; the data establish the dependence on $\rho$, not the functional form suggested by the remark.
* **Birkhoff is worst-case.** For Mess3, $\tau = |1-3x|/(1-x)$ depends only on $x$. It is much larger than the empirical decay rate $\rho$ of the cylinder radii (e.g. $\tau = 0.895$ vs $\rho \approx 0.51$ at $x = 0.05$, $\alpha = 0.85$). Proposition 3 proves that the signal decays geometrically, but not at the observed rate. A sharp rate would need the joint spectral radius of the maps' derivatives on the attractor, which we leave open.
