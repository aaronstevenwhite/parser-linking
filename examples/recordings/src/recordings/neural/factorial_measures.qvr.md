---
title: "Factorial measures of parser state"
description: "The factors that are crossed to define measures of parser state, by input shape, with the number of cells each crossing yields."
---

## Factorial measures of parser state

A measure of parser state is fixed by several choices, such as the quantity that is read, its weight, and whether a level or a change is given. Each row of the following table crosses factors within one input shape, and its last column gives the number of cells that the crossing yields. The six blocks share word identifiers and evidence cuts, though a measure from one block may require information absent from the others. The [measure registry](../../../benchmarks/shared/factorial_state.py) implements every cell as a function of typed evidence, and each cell has an identifier that lists its block and factor levels, e.g. `uncertainty.coarse.shannon.reduction`.

| Block | Input | Factors | Cells |
| --- | --- | --- | ---: |
| Outstanding structure | Weighted precedence graph at both cuts | Total load, critical path, width × unit or observed-position weight × level or change | 12 |
| Structure building and withdrawal | Labeled endpoint sets and the intervening operation trace | Introduction or withdrawal × endpoint difference or trace × unit or affected-span weight | 8 |
| Persistence | Opening and resolution intervals | Still open or just resolved × sum or maximum × word or parser-step clock | 8 |
| Uncertainty | Two laws on comparable hypotheses | Coarse or fine × Shannon or min-entropy × posterior level or entropy reduction | 8 |
| Revision | The same two laws and an edit cost where available | Coarse or fine × Jensen–Shannon divergence or optimal transport | 4 |
| Retrieval | Candidates and cues at each request | Recency or recency with cue match × surprisal of the target or candidate entropy | 4 |
| Total | | | 44 |

The factors specify operators, and fixed-weight cells use the weights defined in the subsections below. An empty set of commitments, or an explicitly recorded absence of operations, yields zero for the associated sum or maximum, whereas a missing trace, probability law, or projection yields an unavailable value. The comparison manifest records the reason for each unavailable value and distinguishes it from a recorded zero.

### Outstanding structure

Let $G_b=(C_b,\preceq_b)$ contain the unresolved commitments at cut $b$. The precedence order is the reflexive transitive closure of the adapter's acyclic dependency relation. Let $A_b(c)$ be the set of already observed word positions to which commitment $c$ pertains.

The two weights are $v_{\mathrm{unit}}(c,b)=1$ and $v_{\mathrm{positions}}(c,b)=|A_b(c)|$. A commitment has zero position weight when its correspondence to observed words is empty.

The three graph valuations are the weighted sum, the maximum chain weight, and the maximum [antichain](https://en.wikipedia.org/wiki/Antichain) weight:

$$
\begin{aligned}
L_v(G_b)&=\sum_{c\in C_b} v(c,b),\\
P_v(G_b)&=\max_{K\ \mathrm{a\ chain}}\sum_{c\in K}v(c,b),\\
W_v(G_b)&=\max_{K\ \mathrm{an\ antichain}}\sum_{c\in K}v(c,b).
\end{aligned}
$$

For each $g\in\{L_v,P_v,W_v\}$, the two temporal levels are $g(G_{b_t^+})$ and $g(G_{b_t^+})-g(G_{b_t^-})$. Position weights are computed from the words available at each cut, so the difference can reflect a changed footprint as well as a changed set of commitments.

The critical path and the width separate arrangements of the same number of commitments. For three unit-weight commitments, a chain and an antichain both have load three, but their critical paths are three and one, and their widths are one and three.

The registry computes $P_v$ by dynamic programming over a topological order and $W_v$ as the total weight minus a maximum flow, which is the weighted form of [Dilworth's theorem](https://en.wikipedia.org/wiki/Dilworth%27s_theorem). For FeatureMG, the [subproof adapter](../../../benchmarks/neural/factorial_subproofs.py) takes the commitments of a retained analysis to be its pending prediction paths and their open structural ancestors, with a child preceding its parent, and takes the footprint of a path to be the overt positions already scanned beneath it. Since this graph is a rooted tree, the adapter evaluates the three valuations by one recursion from the leaves to the root, in which a chain extends the heaviest chain of one child and an antichain is either the node itself or the union of its children's antichains. The [adapter checks](../../../../../checks/test_factorial_adapters.py) require this recursion to equal the registry's six level cells on 300 randomly generated completion trees.

The adapter evaluates each valuation on every retained analysis and averages under the normalized beam weights. The change is the average after the scan minus the average before it, each under its own normalization.

### Structure building and withdrawal

Let $C_t^-$ and $C_t^+$ be sets of adopted structural commitments at the endpoints, with identities that can be matched across the transition. An endpoint introduction is an element of $C_t^+\setminus C_t^-$, and an endpoint withdrawal is an element of $C_t^-\setminus C_t^+$. These sets represent adopted structure. Resolving a pending commitment can thus leave the corresponding structure adopted, in which case it is recorded as a resolution in the persistence block.

Let $\mathcal E_t$ be the multiset of labeled operations between the two cuts. The trace level sums the introductions or withdrawals of the selected kind in $\mathcal E_t$, retaining multiplicity when a commitment is introduced, withdrawn, and introduced again. The endpoint level sums over the relevant set difference, and thus describes the changes that survive at the cuts.

For either level, the unit cost of an affected commitment or operation is one. For the footprint cost, let $A$ be its observed footprint at the relevant cut or trace event, and set

$$
s(A)=|A|,
$$

the number of observed word positions affected, so that $s(\varnothing)=0$. This is the weight $v_{\mathrm{positions}}$ of the previous block applied to a change. It equals the extent $\max(A)-\min(A)+1$ of the affected span when the footprint is contiguous and is smaller when the span has gaps. Reversible operations can contribute to both trace costs even when the adopted structure at the two endpoints agrees.

In the [FeatureMG trace adapter](../../../benchmarks/neural/factorial_trace.py), a node adopted within a scan window has a footprint that is either the new leaf or empty, so the count and the extent coincide there.

Three consequences follow for that adapter, and the adapter writes the corresponding cells directly. First, the introduced endpoint footprint is the number of adopted Merge and Move nodes that dominate the new leaf. Second, the introduced trace unit cell equals the introduced endpoint unit cell. Third, the introduced trace footprint and all four withdrawal cells are zero wherever they are available, since a retained analysis records no withdrawn structure.

The adapter checks require the eight transition cells that the adapter writes to equal the registry's on every scan window of 200 randomly generated derivations.

### Persistence

An interval $j$ has an opening event $o_j$ and, when it is resolved, a resolution event $r_j$. The set $O_t$ contains commitments still open at $b_t^+$, and the set $R_t$ contains commitments with a recorded resolution in the transition from $b_t^-$ to $b_t^+$. Explicitly withdrawn commitments contribute to the [preceding block](#structure-building-and-withdrawal). If the adapter distinguishes resolution from withdrawal, $R_t$ contains the recorded resolutions.

Define $u_{\mathrm{word}}(b)$ as the number of admitted words at event boundary $b$, and $u_{\mathrm{step}}(b)$ as the number of adapter-declared parser steps through $b$. The two duration multisets under a clock $u$ are

$$
D^{\mathrm{open}}_u(t)=\{u(b_t^+)-u(o_j):j\in O_t\},\qquad
D^{\mathrm{resolved}}_u(t)=\{u(r_j)-u(o_j):j\in R_t\}.
$$

Each cell takes the sum or the maximum of one multiset. When every event has a step coordinate, the registry decides membership in $O_t$ and $R_t$ by step order, so that several events at one word boundary are ordered correctly, and the requested clock determines only the age. The adapter checks compare the five persistence cells that the FeatureMG trace adapter writes (`persistence.open.max.word` and the four resolved cells) with the registry on 300 randomly generated windows.

If the parser opens and closes a commitment within a single word, the age on the word clock can be zero while the age on the step clock is positive. Measures on the two clocks thus correspond to different accounts of what contributes to difficulty. A parser-specific step clock retains its declared event granularity across runs.

### Uncertainty and revision

The next two blocks use distributions $p_t^-$ and $p_t^+$ on a declared common carrier of structural hypotheses. A parser that predicts hypotheses at the current word can use its forecast before the word and its conditional distribution afterward. A parser with distributions over differently sized prefix structures can restrict both to a shared structural interface, such as the preceding prefix, when it provides the requisite maps.

The carrier and the alignment procedure are declared before fitting, and each law is normalized on that carrier. Probability mass discarded by pruning, or by a restriction that excludes hypotheses, is recorded. A deterministic forget map, in contrast, sums probability masses and thus preserves their total.

The coarse projection retains the category-level distinctions of that interface, whereas the fine projection retains grammatical features and the commitments associated with the same interface. The fine projection has a deterministic forget map to the coarse projection. For a projection $\pi$, write $p_\pi^\pm=\pi_* p_t^\pm$. When several hypotheses project to the same object, their probability masses add.

For [Shannon entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory)) and [min-entropy](https://en.wikipedia.org/wiki/Min-entropy), respectively, the operators are

$$
H_1(p)=-\sum_z p(z)\log p(z),\qquad
H_\infty(p)=-\log \max_z p(z),
$$

with $0\log0=0$ and natural logarithms. A cell uses either $H(p_\pi^+)$ or $H(p_\pi^-)-H(p_\pi^+)$ in each of the two projections. The realized entropy reduction can be negative. For instance, a word that makes two previously unequal alternatives comparably likely increases posterior entropy.

Revision measures take both projected laws as arguments. They are stated with the [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence) $D_{\mathrm{KL}}(p\Vert q)=\sum_{z:p(z)>0}p(z)\log(p(z)/q(z))$, which has value $+\infty$ if $q(z)$ vanishes on positive mass under $p$. The first comparison uses the [Jensen–Shannon divergence](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence), with $m_\pi=(p_\pi^-+p_\pi^+)/2$:

$$
\mathrm{JS}(p_\pi^-,p_\pi^+)
=\tfrac12 D_{\mathrm{KL}}(p_\pi^-\Vert m_\pi)
+\tfrac12 D_{\mathrm{KL}}(p_\pi^+\Vert m_\pi).
$$

The second uses [optimal transport](https://en.wikipedia.org/wiki/Transportation_theory_(mathematics)). Given a cost $d_\pi(z,z')\ge0$ between projected hypotheses, the transport cost is

$$
\mathrm{OT}_{d_\pi}(p_\pi^-,p_\pi^+)
=\min_{\gamma\in\Gamma(p_\pi^-,p_\pi^+)}
\sum_{z,z'}\gamma(z,z')d_\pi(z,z'),
$$

where each coupling $\gamma$ has the two projected distributions as marginals. The registry solves this linear program for each cost table it receives, and a projection without a cost table leaves the cell unavailable.

In general, $d_\pi$ can be an edit distance between projected structures. The costs that the fits use are simpler.

For FeatureMG, the [scan adapter](../../../benchmarks/neural/factorial_native.py) takes the carrier to be the analysis of the previous word: its lexical category in the coarse projection and its full feature bundle in the fine projection. The law $p^-$ holds the normalized masses after the preceding scan, and $p^+$ holds the masses of the current beam projected through parent pointers onto the same carrier. The coarse cost is 1 between distinct categories. The fine cost is 1 between bundles of different categories, 0.5 between distinct bundles of the same category, and 0 otherwise.

Both costs are path lengths in a tree whose root joins the categories and whose categories join their bundles, and transport on a tree has a closed form in the mass that must cross each edge. With $c$ ranging over categories and $f$ over bundles,

$$
\mathrm{OT}_{\mathrm{coarse}}=\tfrac12\sum_c\big|p^-(c)-p^+(c)\big|,\qquad
\mathrm{OT}_{\mathrm{fine}}=\tfrac14\Big(\sum_c\big|p^-(c)-p^+(c)\big|+\sum_f\big|p^-(f)-p^+(f)\big|\Big).
$$

The coarse cell is thus the [total variation distance](https://en.wikipedia.org/wiki/Total_variation_distance_of_probability_measures) between the category laws, and the fine cell averages it with the total variation distance between the bundle laws. The adapter computes these closed forms in place of the linear program, and the adapter checks require the two to agree to within $10^{-9}$ on 200 randomly generated pairs of beams. Each transport measure is fitted at its own scale, since the projections admit different costs.

The uncertainty and revision blocks can dissociate. Reversing the probabilities 0.9 and 0.1 on two alternatives keeps both entropies fixed and yields positive revision under either measure.

### Retrieval

At a recorded request $e$, let $C_e$ be the candidate items available before retrieval, $a_e(i)$ their ages in admitted words, and $i_e^*$ the target recorded by the corresponding update. The adapter declares the grammatical cues read by that request.

If $k_e$ cues are available, let $r_e(i)$ be the fraction matched by candidate $i$, counting matches to their declared values. An adapter that reports no grammatical cues can support the recency cell, whereas a comparison that adds cue match needs a cue set from the retrieval mechanism.

Two scores are defined for the same candidates and request, and the fixed versions set $\alpha=\beta=1$:

$$
s_{\mathrm{rec}}(i,e)=-\alpha\log(1+a_e(i)),\qquad
s_{\mathrm{cue}}(i,e)=s_{\mathrm{rec}}(i,e)+\beta r_e(i).
$$

For either score, let $q_e(i)=\exp s(i,e)/\sum_{j\in C_e}\exp s(j,e)$. The two readouts are $-\log q_e(i_e^*)$ and $H_1(q_e)$, the former of which requires a target in the candidate set.

Readouts are summed across the requests associated with the same word. Where the parser maintains uncertainty about the retrieved target, the readout is first computed conditional on each trace and then averaged under the declared parser law. A report that a parser issued no retrieval requests is distinct from an interface with no retrieval record.

In the [FeatureMG retrieval adapter](../../../benchmarks/neural/factorial_retrieval.py), a request is a Merge step that retrieves a mover. The candidates are the movers held by the focused prediction, the age of a mover is the number of words admitted since it was created, and the single cue is the category that the selecting feature requires, so that $r_e(i)\in\{0,1\}$. A request with one candidate has $q_e=1$ and contributes zero to both readouts.
