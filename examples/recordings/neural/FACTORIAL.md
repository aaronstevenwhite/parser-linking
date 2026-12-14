# Parser-state measures and formal expectations in EEG and MEG

Suppose we hear *the horse raced past the barn fell*. Before *fell*, *raced* can be the main verb or part of a reduced relative clause. Hearing *fell* can change which analysis the parser favors, which commitments remain unresolved, and which operations the parser performs. A count of unresolved commitments, a change in preference between analyses, and the surprisal of *fell* describe different properties of this prefix, and two of them can have different values even when the third is held fixed.

We ask which properties of an incremental parse predict the time course of a response after controlling for a language model's expectations. We define 44 measures in six blocks, each block a [factorial](https://en.wikipedia.org/wiki/Factorial_experiment) crossing of choices about what is measured and how. With GPT-2 Small and OLMo 2 1B, we compare ordinary word surprisal with a decomposition that assigns separate effects to a formal update and to lexical choice within the formal outcome.

If difficulty tracks the sequence of commitments that must be discharged in order, we would expect the critical-path measure to distinguish arrangements that have the same total load. If difficulty tracks overall load, rearranging an equal-weight set of commitments should contribute little. We also ask whether a parser measure adds less predictive information once the formal and lexical terms have separate response functions.

We begin with the comparisons in the literature that motivate the design. We then state the inputs that a parser must expose, define the six blocks of measures, and describe how a measure is valued on a trace and averaged over analyses. The following sections derive the decomposition of surprisal into formal and lexical terms, specify a crossing of the measures with 100 language-model checkpoints, and give the response model and score for the EEG and MEG pools. We close with the state of the implementation and the complete GPT-2 Small and OLMo 2 1B comparisons on the development and assessment partitions of both pools. The 100-checkpoint crossing is specified here as a design and has not been run.

## What the existing comparisons establish

[Graf et al. (2017)](https://doi.org/10.15398/jlm.v5i1.157) vary the quantity read from a [Minimalist Grammar](https://en.wikipedia.org/wiki/Minimalist_grammar) (MG) parser and the nodes over which it is measured. They combine 40 basic measures into 1,600 ordered pairs, using the second member to break ties in the first. A small subset accounts for the relative-clause contrasts they consider, and which measures succeed depends on the syntactic analysis. Their study motivates varying the measure while holding the parser fixed, and repeating a comparison under a second analysis when the same measure is defined.

[De Santo (2025)](https://doi.org/10.18653/v1/2025.cmcl-1.5) gives an online example of this comparison. A measure based on how long a node remains in the MG parser's priority queue improves fit to word-by-word relative-clause reading times under both AIC and BIC when added to GPT-2 surprisal. This motivates testing the age of outstanding items and the age of recently resolved items on the same trace. In Dutch naturalistic listening, [Slaats et al. (2024)](https://doi.org/10.1162/nol_a_00155) associate higher word surprisal with a later delta-band MEG response to bottom-up node count. We thus consider the time course of a measure's contribution as well as its overall amplitude.

A separate line of work asks how to compare structural distributions at successive prefixes. [Wang et al. (2025)](https://aclanthology.org/2025.coling-main.329/) generate continuations with GPT-2, parse those continuations with spaCy, and use restriction to compare distributions over dependency structures on a common prefix. Their fitted measures predict a critical-region reading-time difference between garden-path sentences and controls in a benchmark of 128 sentences. [Zhou et al. (2026)](https://doi.org/10.18653/2026.emnlp-main.1805) compare [Rényi divergences](https://en.wikipedia.org/wiki/R%C3%A9nyi_entropy#R%C3%A9nyi_divergence) between incremental distributions over dependency parses and find stronger evidence for differences among garden-path constructions than for differences among items within a construction. These analyses motivate comparing belief revision and uncertainty reduction on the same structural projections.

## Inputs to the measure families

Let $w_{1:T}$ be the observed word sequence, $b_t^-$ the cut just before the parser admits $w_t$, and $b_t^+$ the cut just after it finishes the update associated with $w_t$. The cuts describe what the parser can have read, whereas the acquisition clock used to score a response is a separate object. An interval with the same endpoints on a parser-step clock and a word clock can have a different length, and a parser event at a word offset can influence an acquisition sample much later.

A parser adapter declares an input shape and an evidence horizon. For a point or transition the shape specifies the states available at the cuts, and a trace also records the ordered events between them and the identities of commitments that persist across events. A distribution declares its hypothesis carrier, normalization, and available projections, and a retrieval trace declares the requests, candidates, and cues present at each request. Each quantity is evaluated on prefix evidence in the primary analysis, though analyses of a completed proof can be projected and scored separately under the replay horizon.

An adapter is a map from a parser's own representation to the carrier of a measure. For instance, an MG queue and a [Combinatory Categorial Grammar](https://en.wikipedia.org/wiki/Combinatory_categorial_grammar) (CCG) parser can both be projected to a graph of unresolved commitments if their items and precedence relations have the intended interpretation. A precedence edge expresses a dependency among commitments, whereas queue order is a separate relation that describes their processing order. We record each projection with its parser and search policy, and mark the required structure as unavailable where appropriate.

**Renamings and projections.** Let $a \colon X\to X'$ be an admissible change of representation and $\rho(a)$ its action on the output. A measure with components $m_X$ and $m_{X'}$ respects $a$ when

$$
m_{X'}\circ a=\rho(a)\circ m_X.
$$

For a real-valued cost, $\rho(a)$ is the identity; for a returned attachment site, $\rho(a)$ renames the site. Admissible graph isomorphisms preserve order, labels used by the measure, and word positions. A trace transformation inserting a step with no linguistic operation preserves a measure on the word clock, though the same transformation can increase a duration on the parser-step clock.

A projection that forgets information defines a different relation. Given $P_{D\leftarrow C}\colon C\to D$ and a measure on $D$, the [pullback](https://en.wikipedia.org/wiki/Pullback#Precomposition) is $P_{D\leftarrow C}^{*}m=m\circ P_{D\leftarrow C}$. Pullbacks compose according to

$$
P_{D\leftarrow C}^{*}\big(P_{E\leftarrow D}^{*}m\big)
=\big(P_{E\leftarrow D}\circ P_{D\leftarrow C}\big)^{*}m.
$$

This gives a way to check that measuring the coarse carrier after two successive projections agrees with measuring it after their composition. In QVR, the carrier, horizon, and domain can determine the input type of an expression. The input type of a trace measure admits views with the required trace, and a returned category or site can retain its own result type before a later expression assigns a numerical cost. We test representational invariances using matched inputs, then report cells that coincide identically on a given adapter as equivalent on that adapter.

## Factorial measures of parser state

Each row of the table crosses factors within one input shape. The six blocks share word identifiers and evidence cuts, though a measure from one block may require information absent from the others. The [measure registry](../shared/factorial_state.py) implements every cell as a function of typed evidence, and each cell has an identifier that lists its block and factor levels, e.g. `uncertainty.coarse.shannon.reduction`.

| Block | Input | Factors | Cells |
| --- | --- | --- | ---: |
| Outstanding structure | Weighted precedence graph at both cuts | Total load, critical path, width × unit or observed-position weight × level or change | 12 |
| Structure building and withdrawal | Labeled endpoint sets and the intervening operation trace | Introduction or withdrawal × endpoint difference or trace × unit or affected-span weight | 8 |
| Persistence | Opening and resolution intervals | Still open or just resolved × sum or maximum × word or parser-step clock | 8 |
| Uncertainty | Two laws on comparable hypotheses | Coarse or fine × Shannon or min-entropy × posterior level or entropy reduction | 8 |
| Revision | The same two laws and an edit cost where available | Coarse or fine × Jensen–Shannon divergence or optimal transport | 4 |
| Retrieval | Candidates and cues at each request | Recency or recency with cue match × surprisal of the target or candidate entropy | 4 |
| Total | | | 44 |

The factors specify operators, and fixed-weight cells use the weights below. An empty set of commitments or explicitly recorded absence of operations yields zero for the associated sum or maximum, whereas a missing trace, probability law, or projection yields an unavailable value. The comparison manifest records the reason for each unavailable value and distinguishes it from a recorded zero.

### Outstanding structure

Let $G_b=(C_b,\preceq_b)$ contain the unresolved commitments at cut $b$. The precedence order is the reflexive transitive closure of the adapter's acyclic dependency relation. Let $A_b(c)$ be the set of already observed word positions to which commitment $c$ pertains. We define the two weights $v_{\mathrm{unit}}(c,b)=1$ and $v_{\mathrm{positions}}(c,b)=|A_b(c)|$. A commitment can have zero position weight when its correspondence to observed words is empty.

The three graph valuations are weighted sum, maximum chain weight, and maximum [antichain](https://en.wikipedia.org/wiki/Antichain) weight.

$$
\begin{aligned}
L_v(G_b)&=\sum_{c\in C_b} v(c,b),\\
P_v(G_b)&=\max_{K\ \mathrm{a\ chain}}\sum_{c\in K}v(c,b),\\
W_v(G_b)&=\max_{K\ \mathrm{an\ antichain}}\sum_{c\in K}v(c,b).
\end{aligned}
$$

For each $g\in\{L_v,P_v,W_v\}$, the two temporal levels are $g(G_{b_t^+})$ and $g(G_{b_t^+})-g(G_{b_t^-})$. Position weights are computed from the words available at each cut, so the difference can reflect a changed footprint as well as a changed set of commitments. For three unit-weight commitments, a chain and an antichain both have load three, but their critical paths are three and one, and their widths are one and three. This is a comparison between arrangements of the same number of commitments.

The registry computes $P_v$ by dynamic programming over a topological order and $W_v$ as the total weight minus a maximum flow, the weighted form of [Dilworth's theorem](https://en.wikipedia.org/wiki/Dilworth%27s_theorem). For FeatureMG, the [subproof adapter](factorial_subproofs.py) takes the commitments of a retained analysis to be its pending prediction paths and their open structural ancestors, with a child preceding its parent, and takes the footprint of a path to be the overt positions already scanned beneath it. It evaluates each valuation on every retained analysis and averages under the normalized beam weights. The change is the average after the scan minus the average before it, each under its own normalization.

### Structure building and withdrawal

Let $C_t^-$ and $C_t^+$ be sets of adopted structural commitments at the endpoints, with identities that can be matched across the transition. An endpoint introduction is an element of $C_t^+\setminus C_t^-$, and an endpoint withdrawal is an element of $C_t^-\setminus C_t^+$. These sets represent adopted structure: resolving a pending commitment can leave the corresponding structure adopted and is then recorded as a resolution in the persistence block.

Let $\mathcal E_t$ be the multiset of labeled operations between the two cuts. The trace level sums the introductions or withdrawals of the selected kind in $\mathcal E_t$, retaining multiplicity when a commitment is introduced, withdrawn, and introduced again. The endpoint level sums over the relevant set difference, and thus describes the surviving changes at the cuts.

For either level, the unit cost of an affected commitment or operation is one. For the footprint cost, let $A$ be its observed footprint at the relevant cut or trace event, and set

$$
s(A)=|A|,
$$

the number of observed word positions affected, so that $s(\varnothing)=0$. This is the weight $v_{\mathrm{positions}}$ of the previous block applied to a change. It equals the extent $\max(A)-\min(A)+1$ of the affected span when the footprint is contiguous and is smaller when the span has gaps. Reversible operations can contribute to both trace costs even when the adopted structure at the two endpoints agrees.

In the [FeatureMG trace adapter](factorial_trace.py), a node adopted within a scan window has a footprint that is either the new leaf or empty, so the two definitions of $s$ coincide there. Three consequences follow for that adapter. First, the introduced endpoint footprint is the number of adopted Merge and Move nodes that dominate the new leaf. Second, the introduced trace unit cell equals the introduced endpoint unit cell. Third, the introduced trace footprint and all four withdrawal cells are zero wherever they are available, since a retained analysis records no withdrawn structure.

### Persistence

An interval $j$ has an opening event $o_j$ and, when it is resolved, a resolution event $r_j$. The set $O_t$ contains commitments still open at $b_t^+$, and the set $R_t$ contains commitments with a recorded resolution in the transition from $b_t^-$ to $b_t^+$. Explicitly withdrawn commitments contribute to the previous block. If the adapter distinguishes resolution from withdrawal, $R_t$ contains the recorded resolutions.

Define $u_{\mathrm{word}}(b)$ as the number of admitted words at event boundary $b$, and $u_{\mathrm{step}}(b)$ as the number of adapter-declared parser steps through $b$. The two duration multisets under a clock $u$ are

$$
D^{\mathrm{open}}_u(t)=\{u(b_t^+)-u(o_j):j\in O_t\},\qquad
D^{\mathrm{resolved}}_u(t)=\{u(r_j)-u(o_j):j\in R_t\}.
$$

We take the sum or maximum of each multiset. If the parser opens and closes a commitment within a single word, the age on the word clock can be zero with positive age on the step clock. The two clocks thus test different accounts of what contributes to difficulty. A parser-specific step clock retains its declared event granularity across runs.

### Uncertainty and revision

The next two blocks use distributions $p_t^-$ and $p_t^+$ on a declared common carrier of structural hypotheses. A parser that predicts hypotheses at the current word can use its forecast before the word and its conditional distribution afterward. A parser with distributions over differently sized prefix structures can restrict both to a shared structural interface, such as the preceding prefix, when it provides the requisite maps. We declare the carrier and the alignment procedure before fitting, and each law is normalized on that carrier. We record probability mass discarded by pruning or by a restriction that excludes hypotheses, whereas a deterministic forget map sums probability masses and thus preserves their total.

The coarse projection retains the category-level distinctions of that interface, whereas the fine projection retains grammatical features and the commitments associated with the same interface. The fine projection has a deterministic forget map to the coarse projection. For a projection $\pi$, write $p_\pi^\pm=\pi_* p_t^\pm$. When several hypotheses project to the same object, their probability masses add.

For [Shannon entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory)) and [min-entropy](https://en.wikipedia.org/wiki/Min-entropy), respectively, the operators are

$$
H_1(p)=-\sum_z p(z)\log p(z),\qquad
H_\infty(p)=-\log \max_z p(z),
$$

with $0\log0=0$ and natural logarithms. We use either $H(p_\pi^+)$ or $H(p_\pi^-)-H(p_\pi^+)$ in each of the two projections. The realized entropy reduction can be negative: for instance, a word that makes two previously unequal alternatives comparably likely can increase posterior entropy.

Revision measures take both projected laws as arguments. We use the [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence) $D_{\mathrm{KL}}(p\Vert q)=\sum_{z:p(z)>0}p(z)\log(p(z)/q(z))$, with value $+\infty$ if $q(z)$ vanishes on positive mass under $p$. The first comparison uses [Jensen–Shannon divergence](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence), with $m_\pi=(p_\pi^-+p_\pi^+)/2$.

$$
\mathrm{JS}(p_\pi^-,p_\pi^+)
=\tfrac12 D_{\mathrm{KL}}(p_\pi^-\Vert m_\pi)
+\tfrac12 D_{\mathrm{KL}}(p_\pi^+\Vert m_\pi).
$$

The other uses [optimal transport](https://en.wikipedia.org/wiki/Transportation_theory_(mathematics)). Given a cost $d_\pi(z,z')\ge0$ between projected hypotheses, the transport cost is

$$
\mathrm{OT}_{d_\pi}(p_\pi^-,p_\pi^+)
=\min_{\gamma\in\Gamma(p_\pi^-,p_\pi^+)}
\sum_{z,z'}\gamma(z,z')d_\pi(z,z'),
$$

where each coupling $\gamma$ has the two projected distributions as marginals. The registry solves this linear program for any supplied cost table, and a projection without one makes the cell unavailable. In general, $d_\pi$ can be an edit distance between projected structures, though the costs that the fits use are simpler, and we state them as computed.

For FeatureMG, the [scan adapter](factorial_native.py) takes the carrier to be the analysis of the previous word: its lexical category in the coarse projection, and its full feature bundle in the fine projection. The law $p^-$ holds the normalized masses after the preceding scan, and $p^+$ holds the masses of the current beam projected through parent pointers onto the same carrier. The coarse cost is 1 between distinct categories, and the fine cost is 1 between bundles of different categories, 0.5 between distinct bundles of the same category, and 0 otherwise. Both are path lengths in a tree whose root joins the categories and whose categories join their bundles, and transport on a tree has a closed form in the mass that must cross each edge. With $c$ ranging over categories and $f$ over bundles,

$$
\mathrm{OT}_{\mathrm{coarse}}=\tfrac12\sum_c\big|p^-(c)-p^+(c)\big|,\qquad
\mathrm{OT}_{\mathrm{fine}}=\tfrac14\Big(\sum_c\big|p^-(c)-p^+(c)\big|+\sum_f\big|p^-(f)-p^+(f)\big|\Big).
$$

The coarse cell is thus the [total variation distance](https://en.wikipedia.org/wiki/Total_variation_distance_of_probability_measures) between the category laws, and the fine cell averages it with the total variation distance between the bundle laws. The adapter computes these closed forms. We fit each transport measure at its own scale, since the projections admit different costs. Reversing the probabilities 0.9 and 0.1 on two alternatives keeps both entropies fixed and yields positive revision under either measure, which is the contrast between the uncertainty and revision blocks.

### Retrieval

At a recorded request $e$, let $C_e$ be the candidate items available before retrieval, $a_e(i)$ their ages in admitted words, and $i_e^*$ the target recorded by the corresponding update. The adapter declares the grammatical cues read by that request. If $k_e$ cues are available, let $r_e(i)$ be the fraction matched by candidate $i$, counting matches to their declared values. An adapter reporting no grammatical cues can support the recency cell, whereas a comparison that adds cue match needs a cue set from the retrieval mechanism.

We define two scores for the same candidates and request, with the fixed versions setting $\alpha=\beta=1$.

$$
s_{\mathrm{rec}}(i,e)=-\alpha\log(1+a_e(i)),\qquad
s_{\mathrm{cue}}(i,e)=s_{\mathrm{rec}}(i,e)+\beta r_e(i).
$$

For either score, let $q_e(i)=\exp s(i,e)/\sum_{j\in C_e}\exp s(j,e)$. The two readouts are $-\log q_e(i_e^*)$ and $H_1(q_e)$, the former of which requires a target on the candidate set. We sum readouts across the requests associated with the same word. Where the parser maintains uncertainty about the retrieved target, we first compute the corresponding readout conditional on each trace and average under the declared parser law. A report that a parser issued no retrieval requests is distinct from an interface with no retrieval record.

In the [FeatureMG retrieval adapter](factorial_retrieval.py), a request is a Merge step that retrieves a mover. The candidates are the movers held by the focused prediction, the age of a mover is the number of words admitted since it was created, and the single cue is the category that the selecting feature requires, so that $r_e(i)\in\{0,1\}$. A request with one candidate has $q_e=1$ and contributes zero to both readouts.

## Valuing a trace and averaging over analyses

The parser's probability of an analysis and the cost assigned to that analysis are two parameters of the linking model. The first comparison keeps the parser law fixed and changes the cost. For learned valuations, let $\tau(c)$ be the type of a commitment or an operation and replace its fixed weight $v(c)$ with $v_\eta(c)=v(c)\exp\eta_{\tau(c)}$. We impose $\sum_k\eta_k=0$ over learned types, so the geometric mean of the multipliers is one. Under a homogeneous readout, this removes the exchange between a global scale on the costs and the response coefficient. We estimate the weights on training recordings and select shrinkage on development recordings. A parser reweighting experiment would change the law itself and will be reported separately.

Some readouts can be averaged without enumerating the derivations. Suppose an edge $e$ has weight $p_e$ and contributes an additive feature $f_e$, and map $e$ to $(p_e,p_e f_e)$. Given a commutative weight [semiring](https://en.wikipedia.org/wiki/Semiring) and a semimodule of features, the expectation semiring ([Li & Eisner, 2009](https://doi.org/10.3115/1699510.1699517)) has operations

$$
\begin{aligned}
(a,u)\oplus(b,v)&=(a+b,u+v), \qquad 0_{\oplus}=(0,0),\\
(a,u)\otimes(b,v)&=(ab,b\,u+a\,v), \qquad 1_{\otimes}=(1,0).
\end{aligned}
$$

The weight operations are associative and distribute, and the semimodule action distributes over addition of both weights and features. These laws give the same value for an expanded sum over derivations and a packed computation that shares subderivations. With nonnegative real weights, the goal evaluates to $(Z,H)$ where

$$
Z=\sum_d p(d),\qquad H=\sum_d p(d)\sum_{e\in d}f_e,\qquad
\mathbb E[f(D)]=H/Z
$$

for $Z>0$. [Li & Eisner (2009)](https://doi.org/10.3115/1699510.1699517) derive first- and second-order expectation semirings for computing such moments over packed translation forests. With an exponential tilt $p_\eta(d)=p_0(d)\exp(\eta^\top f(d))$, $\nabla_\eta\log Z_\eta=\mathbb E_\eta[f(D)]$ under the normalized tilted law, assuming the sums and derivatives exist. This is a way to compute a parser reweighting and its derivatives when the features factor appropriately. Width, transport, and some interval readouts require access to a projected graph, a distribution, or a trace, and they can be evaluated there, or on an augmented packed state when that representation retains the needed structure.

**Average measure and predictive mixture.** Let $D$ be a parser trajectory and let $C_D$ be its history of readouts, aligned to word events and intervals. An encoding using the average readout has a predictive density of the form $p(y\mid \mathbb E[C_D],\theta)$. The trajectory mixture instead has density $\mathbb E_D[p(y\mid C_D,\theta)]$. A linear mapping can give the same predicted mean under the two constructions, while varying component means changes the mixture's variance and log density. For a nonlinear mapping, even the means can differ.

We predeclare which construction is being tested. For a trajectory mixture we evaluate one compatible trajectory throughout each likelihood calculation, including overlapping time windows. This preserves dependence across readouts from the same trajectory. A causal prior on trajectories can be specified by $\prod_t p_G(S_t\mid S_{<t},w_{\le t})$, where each factor receives input permitted by its cut. An analysis that smooths earlier decisions using later words uses a replay horizon and belongs to a separate comparison. The average-readout analysis is the first crossed fit, and it can be compared with mixture fits on cells for which the parser exposes a usable joint law.

## Formal and lexical expectations from each language model

[Roark et al. (2009)](https://doi.org/10.3115/1699510.1699553) derive lexical and syntactic expectation measures from the successive operations of a lexicalized incremental top-down parser. Their additive partition follows the parser's own factorization. [Arehalli et al. (2022)](https://doi.org/10.18653/v1/2022.conll-1.20) obtain CCG supertag expectations from a neural language model and use them together with ordinary word surprisal in reading-time models. Their syntactic score is $-\log\sum_c p_{\mathrm{pre}}(c)q_{\mathrm{post}}(c)$, using a prior and posterior over supertags at the observed word. It predicts difficulty under ambiguity, though it underestimates the human garden-path effect in their tests. This gives a precedent for linking separate lexical and formal predictors to a response.

[Heilbron et al. (2022)](https://doi.org/10.1073/pnas.2201968119) aggregate GPT-2 lexical predictions to part-of-speech expectations and study their contributions alongside other predictions in naturalistic EEG and MEG. This provides a precedent for using multiple linguistic projections of a single model on acquisition-aligned observations. In a study of the model's own computations, [Eisape et al. (2022)](https://doi.org/10.18653/v1/2022.findings-emnlp.203) intervene on GPT-2 activations using their MLP Action Probe and shift the model's preference at an ambiguity between an object noun phrase and a zero-complement analysis. An external parser can identify how probability is distributed among outcomes we define, whereas evidence about which internal computations produce that distribution would require an intervention or a separate test of the model.

### A joint law over words and formal outcomes

Let $h=w_{<t}$ and let $p_M(w\mid h)$ be the next-word law for language model $M$ under a declared scoring protocol. For each candidate $w$ the incumbent parser $G$ estimates $q_G(z_3\mid h,w)$ over its formal outcomes for that candidate. We fix the parser, its calibration, and its search policy across the language-model sample, and every candidate starts from the same state at prefix $h$. The finest outcome records the category assigned to the word, its grammatical features, and the commitments or operations licensed by the word at this cut, whereas the two coarser outcomes retain the category and features, and the category alone.

Writing $\rho_{32}\colon Z_3\to Z_2$ and $\rho_{21}\colon Z_2\to Z_1$ for the forget maps gives $q_2=(\rho_{32})_*q_3$ and $q_1=(\rho_{21})_*q_2$. Each coarsening sums over the entire preimage. Thus the three projections give three estimates of the formal update under the same parser annotation and word law.

For each projection $\ell$, the joint law and its formal prior are

$$
p_\ell(w,z\mid h)=p_M(w\mid h)q_\ell(z\mid h,w),\qquad
p_\ell(z\mid h)=\sum_v p_M(v\mid h)q_\ell(z\mid h,v).
$$

Each $q_\ell$ is normalized, so summing the joint over $z$ gives $p_M(w\mid h)$. This construction makes the prior over formal outcomes depend on how $M$ distributes probability over possible continuations of the same prefix. We compute it from candidate continuations rather than from the analyses of the words that happened to be recorded.

### The additive identity

For a word with positive probability and each $z$ with $q_\ell(z\mid h,w)>0$, Bayes's rule gives

$$
\log\frac{q_\ell(z\mid h,w)}{p_\ell(z\mid h)}
=\log p_\ell(w\mid h,z)-\log p_M(w\mid h).
$$

Averaging this equality under $q_\ell(z\mid h,w)$ and rearranging yields

$$
\begin{aligned}
S_M(w,h)&=-\log p_M(w\mid h)=F_{M,\ell}(w,h)+L_{M,\ell}(w,h), \tag{1}\\
F_{M,\ell}(w,h)&=D_{\mathrm{KL}}\big(q_\ell(Z\mid h,w)\Vert p_\ell(Z\mid h)\big),\\
L_{M,\ell}(w,h)&=\mathbb E_{q_\ell(Z\mid h,w)}[-\log p_\ell(w\mid h,Z)].
\end{aligned}
$$

The first term measures the update about the chosen formal object, and the second averages lexical surprisal within that outcome over the parser's analyses of the word. Both terms are nonnegative. For a deterministic category assignment $z_w$, the formal term is $-\log p_\ell(z_w\mid h)$ and the lexical term is $-\log p_\ell(w\mid h,z_w)$. The identity also applies when the word has several possible formal outcomes. [Zhou et al. (2026, §3.2)](https://doi.org/10.18653/2026.emnlp-main.1805) apply an earlier decomposition to syntactic belief update and call the second term reconstruction information. Their comparison of Rényi divergences motivates revision measures beyond the KL update, though the additive identity here uses KL.

The [expectation scorer](../shared/expectation_scores.py) evaluates (1) on a finite support. It normalizes the candidate log weights of $M$ over the candidates with finite weight, forms the prior $p_\ell(z\mid h)$ by summing the parser's outcome distributions under those weights, and computes

$$
F=\max\Big\{0,\ \sum_z q(z)\big[\log q(z)-\log p(z)\big]\Big\},\qquad
L=\sum_z q(z)\max\big\{0,\ \log p(z)-\log p(w)-\log q(z)\big\},
$$

where $q=q_\ell(\cdot\mid h,w)$ for the observed word, $p(z)=p_\ell(z\mid h)$, and $p(w)=p^C_M(w\mid h)$ is the normalized probability of the observed word. The summand of $L$ is $-\log p_\ell(w\mid h,z)$ by Bayes's rule. Both are nonnegative in exact arithmetic, and the two bounds at zero remove negative values that arise from rounding. The scorer rejects a word for which $|F+L-S|$ exceeds $10^{-8}$. It writes $S$, $F$, and $L$ as the columns `matched_word_surprisal`, `formal_belief_update`, and `conditional_lexical_surprisal`, with an availability indicator, for the projections named `category`, `features`, and `operations`.

For two adjacent projections, write $z_f$ for the fine outcome and $z_c=\rho(z_f)$ for the coarse outcome. The KL chain rule gives the amount of update lost when we forget distinctions.

$$
F_f-F_c=
\mathbb E_{q_c(z_c\mid h,w)}
 D_{\mathrm{KL}}\big(q_f(z_f\mid h,w,z_c)\Vert p_f(z_f\mid h,z_c)\big)
 \ge 0.
$$

Thus $F_1\le F_2\le F_3$ and $L_1\ge L_2\ge L_3$ on the same word law, with equality when the corresponding conditional fine distributions agree, and the total is constant. These equalities and inequalities are checks on the joint estimation, and the [projection check](factorial_predictors.py) requires equal word scores, nondecreasing formal scores, and nonincreasing lexical scores across the three projections to within $10^{-8}$. The interpretation of $L_\ell$ depends on the projection: grammatical information can still affect which lexical item is favored within an outcome.

### Word support, truncation, and left context

An autoregressive model provides conditional probabilities for tokens, whereas a normalized whole-word law requires a declared start and completion rule for the linguistic unit. For a native law we partition generated continuations by their first complete unit and sum the probabilities of the compatible token paths. In schematic form, writing $\mathcal T_h(w)$ for the disjoint stopping paths that yield $w$,

$$
p_M(w\mid h)=\sum_{\boldsymbol t\in \mathcal T_h(w)}
    \prod_{j=1}^{|\boldsymbol t|}
    p_M(t_j\mid \operatorname{tok}(h),t_{<j}).
$$

The convention records treatment of punctuation, separators, sentence end, and token paths crossing a boundary. A scorer that sums log probabilities along the recorded tokenization produces a useful raw word-aligned column, though an exact partition of that column requires a verification that it corresponds to the same next-unit event law. We store the actual left context used to score each word, impose a comparable text-level context window across models, and use the same onset and offset alignment for all predictors from that word.

For a finite-support comparison, we fix a candidate policy before fitting and keep that policy across models. An inductive protocol selects $C(h)$ using only the permitted prefix and a candidate inventory frozen outside the assessment transcripts. The initial development protocol fixes $C$ to all normalized word forms in the locked stimuli. This has a transductive vocabulary because it uses the transcripts to determine the set, even though each candidate's score uses only left context.

If the native mass $m_C=\sum_{w\in C(h)}p_M(w\mid h)$ is positive, restrict and renormalize as $p_M^C(w\mid h)=p_M(w\mid h)/m_C$ for $w\in C(h)$. Then $S_M^C=S_M+\log m_C$ on the common set. We use this restricted score and the corresponding restricted factors together. A protocol that retains a single pooled tail can instead assign the tail an explicit word symbol and an annotation distribution, in which case the fitted factors describe the resulting outcome space, including the tail. We report excluded words, retained word mass when known, and coverage by model, projection, and recording.

Models without native next-word probabilities require a separate scoring protocol. For masked models, a possible protocol iteratively scores tokens with a mask following the permitted left context and the candidate tokens already entered. Each query contains only the permitted left context, the preceding candidate tokens, and the mask and boundary markers declared by the scoring protocol. We use the same boundary rule for all candidates. Given scores $a_M(w,h)$ on the common support, define

$$
\widetilde p_M^C(w\mid h)=
\frac{\exp a_M(w,h)}{\sum_{v\in C(h)}\exp a_M(v,h)}.
$$

The identity holds for this normalized distribution. We analyze it with autoregressive scores restricted to the same support and report that comparison separately from native word probabilities. This keeps the probability normalization and conditioning information fixed within a comparison.

A candidate with unsupported analysis receives the reserved formal outcome $\bot$, which retains the candidate's probability in the joint and survives each forget map. Separate provenance records the parser's failure, search truncation, or unsupported input. We store its marginal mass and whether the observed word maps there. A formal comparison whose declared coverage rule fails remains unavailable.

If a scorer needs a floor, one option is a smooth mixture $\widetilde p=(1-\epsilon)p+\epsilon\nu$ with a fixed $0<\epsilon<1$ and a reference law $\nu$ that has positive mass on each word in the declared alphabet. We recompute $S,F,L$ under $\widetilde p$ and label the result as smoothed. A true zero-probability observed event has infinite surprisal under the unsmoothed law.

When an entire cell lacks a prerequisite, we omit that cell from the matched contrast and report the missing prerequisite. For occasional unavailability within a supported cell, one declared protocol is to give the missing word's readout zero event amplitude and include a separate availability indicator in both the baseline and augmented fit. For sampled recordings we align this indicator to the same evidence boundary as the measure. The indicator distinguishes this modeled absence from an available readout of zero. We keep the evaluated observations, timing, and missingness treatment matched in each contrast.

### Regression residuals and the formal split

A cross-fitted regression asks a different question about overlap. If $U_t$ is a fixed set of parser measures and $X_t$ a set of permitted word controls, fit $g_M$ on training text to predict $S_M$ and evaluate

$$
R_{M,t}=S_M(w_t,h_t)-\widehat g_M^{(-b)}(U_t,X_t)
$$

on a held-out text block $b$. The predictions of $g_M$ quantify how much surprisal is recoverable from the specified measures under its fitting rule. The residual changes if the predictors, function class, or training text changes, and its values can be negative. We can report this comparison alongside the additive split, treating it as a measure of statistical overlap. The conditional lexical term $L_\ell$ is defined by a probability law and can still include grammatical information within the chosen formal outcome.

## The 100-model crossing

We freeze a sample of 100 checkpoints before inspecting the factorial assessment. The sample starts with documented families and uses matched comparisons to distinguish model size, architecture, and training regime where coverage permits. Base and instruction-tuned versions of a checkpoint test a within-lineage change when both exist, and a sequence of checkpoints from the same pretraining run gives a training-budget contrast. Differences between dense Transformers, state-space models, and hybrids are estimable where parameter counts and training conditions overlap. Checkpoints from one recipe are related observations.

The manifest records repository and revision, nominal context length, vocabulary size, architecture, attention and position scheme where documented, training regime, and total and active parameter counts. The scoring receipt must identify the tokenizer and effective left context actually used. We record the documented training budgets and mark missing values. We examine the sample's rank and overlap before fitting interactions, and check whether dropping one lineage removes a planned level. This matters because the inherited candidate inventory includes reasoning checkpoints only among dense Transformers, and includes state-space and hybrid checkpoints only among base models. We set stratum quotas after verifying the matched sets and scoring contracts, before looking at assessment outcomes. The [provisional checkpoint panel](MODEL-SAMPLE.md) records the pinned candidate revisions and the estimability audit.

For a candidate pool, let $x_m$ be an inclusion indicator, let $I_{mg}$ mark membership in design stratum $g$, and let $n_g$ be its provisional target count. A concrete panel selection minimizes $\sum_g w_g|\sum_m I_{mg}x_m-n_g|$ subject to $\sum_m x_m=100$ and the inclusion of both members of each selected matched comparison. The weights $w_g$ and caps within a lineage are fixed using coverage and documentation. Before freezing the panel, we check whether each planned contrast lies in the row space of its design matrix; equivalently, a coefficient contrast must be orthogonal to every direction in the design's null space. Under a rank deficiency, we keep the estimable contrasts and report the levels that remain confounded.

**Comparisons within a checkpoint.** Let $B$ denote the common acoustic, word, and parser-search controls, and let $C_j$ be one eligible measure cell. For each $M$ we compare the following matched fits.

| Word expectations | Matched baseline | Augmented fit |
| --- | --- | --- |
| Intact surprisal | $B+S_M$ | $B+S_M+C_j$ |
| Category split | $B+F_{M,1}+L_{M,1}$ | $B+F_{M,1}+L_{M,1}+C_j$ |
| Category and feature split | $B+F_{M,2}+L_{M,2}$ | $B+F_{M,2}+L_{M,2}+C_j$ |
| Finest split | $B+F_{M,3}+L_{M,3}$ | $B+F_{M,3}+L_{M,3}+C_j$ |

Each baseline is fitted once per analysis regime and matched observation set. The intact row has a single surprisal link, whereas the split rows learn separate links for $F$ and $L$. When those links are linear, share their anchors and lag basis, and have equal coefficients, $F+L=S$ recovers the intact link. We compare the estimable difference between links as well as the additional fit from including $C_j$. The operators, parameter budget, and fitting rule for $C_j$ are the same in the intact and split comparisons. The four rows yield at most $4+4\cdot44=180$ distinct fits per checkpoint in one modality and scoring regime. Across 100 eligible checkpoints, that is at most 18,000 fits and 17,600 matched gains per modality and scoring regime. These counts assume complete cell availability and one common observation set in each row.

The parser-only columns depend on the parser and stimulus, so they can be computed once for a frozen parser and reused across checkpoints. The prior over formal outcomes involves $p_M$ and is calculated separately for each language model and scoring regime. The parser's annotation of a word candidate can be reused when the candidate, prefix, and parser state agree. We retain digests of each stimulus, parser checkpoint and feature table, scoring manifest, candidate policy, projection, and assembly. This separates changes in a feature computation from changes in the fit.

**Contrasts over measures.** Let $D_j$ be the held-out gain for cell $j$ relative to its matched word-expectation baseline. A factor contrast between levels $a$ and $a'$ within one block is

$$
\mathcal C(a,a')=\frac{1}{|J|}
 \sum_{k\in J}\big(D_{a,k}-D_{a',k}\big),
$$

where $J$ contains the matched settings of the remaining factors. We keep the same model, parser, rows, folds, and scoring regime for both cells in each difference. A difference of two such contrasts specifies an interaction: for instance, the difference between trace and endpoint measurements may be larger for withdrawals than for introductions. For confirmatory interpretation we freeze the contrasts, their grouping, and the multiplicity procedure before scoring independent recordings. We estimate uncertainty from paired listener or recording blocks and report model-lineage-level variation alongside checkpoint-level variation. This allows a gain common to several checkpoints from one family to be distinguished from a gain recurring across independent families.

## Matched fits on the full EEG and MEG assemblies

The development benchmark uses the locked Alice EEG assembly of 39 listeners and 60 common channels and the locked MEG-MASC assembly of 196 acquisitions from 27 listeners, with 3,381 annotated story segments and 208 common sensors. Both use 20 Hz recordings. In the existing split the EEG assessment consists of eight listeners to the same chapter, whereas the MEG split uses tasks 0 and 1 for training, task 2 for development, and task 3 for assessment. Task 3 tests new story segments and can include listeners whose other tasks contributed to training. The pooled analysis records each acquisition's clock, geometry, annotation intervals, and calibration mask. The [neural guide](README.md) describes the assembly and the earlier results.

**Alignment and response model.** We use features only after the cut at which the parser has computed them. For spoken text, after-word features such as $S,F,L$ and realized update costs use the word offset under the existing alignment convention. A state available before the word can be held over the interval in which it was available, honoring resets and gaps. A measure computed using the word that triggers a parser restart becomes available at that word's offset. The 44 initial readouts are defined at the end of each scan window and enter as offset events. The anchor is part of a cell's analysis contract and stays fixed when the language model or its scoring regime changes.

Represent predictor $j$ in recording $r$ by a signed measure $X_{r,j}$ on that recording's clock. A word event has an atom at its anchor, and a held state contributes a density on its availability interval. If $k_\ell$ is lag basis function $\ell$ of the [source model](neural_models.qvr.md#lag-basis-and-design-matrix), the lagged predictor at sample $\tau$ is

$$
Z_{r,j,\ell}(\tau)=\int k_\ell(\tau-s)\,dX_{r,j}(s).
$$

Let $A_r$ be the fixed calibrated lead field from the common source basis to that recording's sensors and let $\beta_{j,\ell}$ be source coefficients. The predicted mean response has the form

$$
\mu_r(\tau)=b_r(\tau)+A_r\sum_{j,\ell}\beta_{j,\ell}Z_{r,j,\ell}(\tau).
$$

The nuisance term and predictors include the same acoustic envelope and onsets, ordinary word controls, and search indicators in each matched comparison. The EEG reference, MEG geometry, calibration, segmentation, rejection masks, lag basis, and penalty-selection rule are held fixed. The primary time-course comparisons use the existing triangular lag basis and a common residual family across paired fits. A comparison using Gaussian and Student autoregressive innovations treats the residual family as a separate condition and compares predictors within each condition.

A later analysis can allow the parser measure to modulate response gain or latency. For instance, an anchored event can contribute $A_t k(\tau-a_t-\lambda_t)$ with $A_t=A_{0t}\exp(\gamma C_t)$ and a bounded nonnegative delay $\lambda_t$ depending on the same measured state. The gain-only and latency-only models can be compared on the same held-out observations with the same nuisance terms. The finding of [Slaats et al. (2024)](https://doi.org/10.1162/nol_a_00155) about timing motivates this extension, though the first factorial analysis compares measure definitions while the encoding form is fixed.

**Scoring and scope.** We estimate parameters on training observations and select regularization and other declared choices on development observations. The assessment refits with the selected settings and evaluates held-out recordings with aligned masks. For an evaluation block $r$ with $N_r$ scored sensor samples, the paired gain is

$$
D_{r,M,\ell,j}
= \frac{\log p_{\mathrm{aug}}(y_r)-\log p_{\mathrm{base}}(y_r)}{N_r}.
$$

Both densities use the same observed response, including the same conditional history for autoregressive terms. We report differences in nats per sensor sample and aggregate the paired block differences under a declared listener weighting. In MEG, we combine blocks within listener before resampling listeners and can also report differences by held-out task or story. We report sensor sample counts as coverage and use the listener or declared recording block as the unit of paired inference.

The [summary script](factorial_results.py) computes the interval for each gain and contrast by a paired listener [bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)). It resamples listeners with replacement 2,000 times, keeps each sampled listener's blocks under both fits, and reports the 2.5th and 97.5th percentiles of the resampled mean difference. The intervals are pointwise, with no adjustment for the number of cells.

The locked assemblies have already been used for model development and assessment. The [follow-up assessment](README.md#follow-up-assessment) reports a small Gaussian EEG average driven by one listener, with intervals including zero, and an effectively tied MEG comparison against the matched audio and GPT-2 baseline. The factorial runs on those assemblies extend that development evidence. An independent evaluation requires recording cohorts whose responses were never used to select the parser features, formal projections, model sample, or encoding rules. Generalization to new listeners and generalization to new stories are separate claims, and we will distinguish those splits when selecting an independent cohort.

## Implementation and open comparisons

The library already represents typed point and transition measures, prefix and replay horizons, parameterized expressions, and expectation-semiring aggregation. The trained causal FeatureMG adapter and the neural pipeline provide structural readouts, time alignment, and matched likelihoods on the original recording pools. On the development recordings, adding the original, history, and native FeatureMG measures to the acoustic and raw-surprisal controls increased mean log density by about $2.31\times 10^{-5}$ nats per sensor sample in EEG and $1.95\times 10^{-8}$ in MEG with either GPT-2 or OLMo 2. We used those same development recordings to select penalties, and each paired listener interval included zero. These exploratory raw-surprisal fits precede the 44-cell crossing.

The staged scorer produces per-model token-sequence scores using left context and calibrates them to the fixed transcription-derived word support. It retains the raw score as a separate artifact. The finite-support scores are surrogate word probabilities under the declared normalization. For each candidate, the FeatureMG causal tagger starts from the observed prefix and evaluates candidate scans using supported surface lexicon tags, and an explicit unparsed outcome carries the mass of candidates with no retained scan. The category forecast shares a retained beam within each grammatical category and restricts it to the candidate's feature bundles. A separate per-signature search can quantify sensitivity to this approximation. After a failed observed scan, the following prefix begins from an initial state. The staged calculations provide category, category-and-feature, and category-feature-operation projections and independently paired neural fits.

The scorer checks normalization and the equality of $S$ with $F+L$ in (1) on the declared support, and the design requires preservation of the word marginal and monotonicity under the two forget maps. Each matrix entry records the parser search, lexical support, and projection availability needed to recreate the fit. The FeatureMG adapter defines all 44 cells under the stated carriers: the pending-subproof graph defines outstanding structure, the retained proof trace defines persistence and transition measures, and the Merge selector defines the cue at mover retrieval. The adapter records exact structural equivalences and zeros. The queue projection remains a sensitivity analysis for the cells it can express.

Across 461,351 recorded word events, 35 cells varied in every split for EEG and MEG. The introduced trace footprint, four withdrawal cells, and four local retrieval cells were zero wherever available. A word with no retained retrieval request and one with a singleton candidate set both yield zero retrieval cost under the declared normalization. We retain the nine zero-valued cells in the fit inventory, though graded-effect contrasts depend on cells that vary within the relevant split. The [range and availability audit](FACTORIAL-RUNS.md#factorial-contrasts) produces these counts.

## Anchor results

For GPT-2 Small and OLMo 2 1B, we fit all 44 cells at each of the three formal projections. Each cell was fitted against two baselines with the same controls, one with matched finite-support word surprisal and one with separate formal and lexical terms. We also fit an ordinary raw-surprisal arm once per checkpoint and modality. The 12 development reports set the penalties for the 12 assessment reports. The response model estimates a separate lagged source coefficient for each readout, and the graph weights are those defined above.

In EEG, the change in footprint-weighted subproof width was the only cell whose 95% pointwise listener intervals were above zero in both partitions for both checkpoints with the intact word baseline. With the category split, adding this measure increased assessment log density by $2.17\times10^{-6}$ nats per sensor sample for GPT-2 and $2.22\times10^{-6}$ for OLMo 2, with corresponding intervals of $[0.80,3.64]\times10^{-6}$ and $[0.81,3.73]\times10^{-6}$. The feature and operation splits gave similar gains for this cell.

In MEG, some cells had positive pointwise intervals in assessment. For instance, coarse posterior min-entropy improved the feature-split fit by about $1.30\times10^{-8}$ nats per sensor sample for both checkpoints, though its development intervals included zero. No MEG cell gave a positive interval in both partitions for both checkpoints on any of the baseline families. The formal and lexical split alone also had no positive pointwise interval relative to matched word surprisal in either modality's assessment.

These intervals come from the same two recording pools and are pointwise across the factorial comparisons. Repeating the fit across checkpoints holds those responses fixed. The EEG result thus motivates a comparison on a new cohort with the width measure fixed in advance. A potential worry is that a single cell among 44 with a positive interval is what chance alone would produce. While the agreement across two checkpoints and two partitions is some protection, the checkpoints share the responses, the parser, and the measure, so their agreement is not independent evidence, and the worry cannot be resolved on these pools.

The values in this section are those of the original fits, whose development and assessment summaries the anchor predictor archive holds under `reference/`. The [replay guide](FACTORIAL-RUNS.md) gives the commands that refit the comparisons and measure their difference from those summaries, and the [checkpoint panel](MODEL-SAMPLE.md) lists the models of the planned crossing.

## References

- Arehalli, S., Dillon, B., & Linzen, T. (2022). Syntactic surprisal from neural models predicts, but underestimates, human processing difficulty from syntactic ambiguities. *Proceedings of the 26th Conference on Computational Natural Language Learning*, 301–313. [doi:10.18653/v1/2022.conll-1.20](https://doi.org/10.18653/v1/2022.conll-1.20)
- De Santo, A. (2025). Capturing online SRC/ORC effort with memory measures from a Minimalist parser. *Proceedings of the Workshop on Cognitive Modeling and Computational Linguistics*, 24–35. [doi:10.18653/v1/2025.cmcl-1.5](https://doi.org/10.18653/v1/2025.cmcl-1.5)
- Eisape, T., Gangireddy, V., Levy, R., & Kim, Y. (2022). Probing for incremental parse states in autoregressive language models. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 2801–2813. [doi:10.18653/v1/2022.findings-emnlp.203](https://doi.org/10.18653/v1/2022.findings-emnlp.203)
- Graf, T., Monette, J., & Zhang, C. (2017). Relative clauses as a benchmark for Minimalist parsing. *Journal of Language Modelling*, 5(1), 57–106. [doi:10.15398/jlm.v5i1.157](https://doi.org/10.15398/jlm.v5i1.157)
- Heilbron, M., Armeni, K., Schoffelen, J.-M., Hagoort, P., & de Lange, F. P. (2022). A hierarchy of linguistic predictions during natural language comprehension. *Proceedings of the National Academy of Sciences*, 119(32), e2201968119. [doi:10.1073/pnas.2201968119](https://doi.org/10.1073/pnas.2201968119)
- Li, Z., & Eisner, J. (2009). First- and second-order expectation semirings with applications to minimum-risk training on translation forests. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 40–51. [doi:10.3115/1699510.1699517](https://doi.org/10.3115/1699510.1699517)
- Roark, B., Bachrach, A., Cardenas, C., & Pallier, C. (2009). Deriving lexical and syntactic expectation-based measures for psycholinguistic modeling via incremental top-down parsing. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 324–333. [doi:10.3115/1699510.1699553](https://doi.org/10.3115/1699510.1699553)
- Slaats, S., Meyer, A. S., & Martin, A. E. (2024). Lexical surprisal shapes the time course of syntactic structure building. *Neurobiology of Language*, 5(4), 942–980. [doi:10.1162/nol_a_00155](https://doi.org/10.1162/nol_a_00155)
- Wang, D., Sadrzadeh, M., Stanojević, M., Chow, W.-Y., & Breheny, R. (2025). Extracting structure from an LLM - how to improve on surprisal-based models of human language processing. *Proceedings of the 31st International Conference on Computational Linguistics*, 4938–4944. [aclanthology.org/2025.coling-main.329](https://aclanthology.org/2025.coling-main.329/)
- Zhou, A., Stanojević, M., & Hale, J. T. (2026). Syntactic belief update as the driver of garden path processing difficulty. *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, 41137–41156. [doi:10.18653/2026.emnlp-main.1805](https://doi.org/10.18653/2026.emnlp-main.1805)
