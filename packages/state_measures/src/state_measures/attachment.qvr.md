---
title: "Attachment preferences under renaming"
description: "An equivariance theory for attachment preferences, checked exhaustively on a finite agenda model and through sort-indexed expression terms."
---

A measure of attachment preference should not depend on how the candidate sites are named. In *the spy saw the cop with the binoculars*, the prepositional phrase
can attach to the verb phrase headed by *saw* or to the noun phrase *the cop*.
Which of two such sites a parser prefers has informed theories of parsing since
at least [Frazier and Fodor
(1978)](https://doi.org/10.1016/0010-0277%2878%2990002-1), and a measure that
reports the preference returns a site where most measures return a number.
Recording the two sites requires labeling them, say as site A and site B, and
the labels belong to the notation and not to the parser. A measure whose
answer changed in substance when the labels were exchanged would thus be
reporting on the notation.

The requirement is that the measure follow the labels and nothing else: if an
analysis prefers site A, then after the names of the two sites are exchanged,
the same analysis should be reported as preferring site B. This module states
that requirement as an equation, namely that choosing a site commutes with
renaming the candidates. It does so in four steps. It states the equation in a
[theory](https://quivers.dev/reference/qvr/theories/), relates it to a second
theory of ranked agendas, gives a finite model in which Quivers checks the
equation exhaustively, and builds a small language of typed expressions in
which the two orders of operation are two terms that can be evaluated and
compared.

## Equivariance

The theory `Preference` has two sorts, $\mathrm{Analysis}$ and
$\mathrm{Site}$, and three operations: a renaming $\rho$ of analyses
(`relabel`), a renaming $\varepsilon$ of sites (`exchange`), and the choice
$\pi$ of a site (`prefer`). Its first two equations say that each renaming is
an [involution](https://en.wikipedia.org/wiki/Involution_%28mathematics%29), so
that exchanging two names twice restores them:

$$
\rho \circ \rho = \mathrm{id}_{\mathrm{Analysis}}, \qquad \varepsilon \circ \varepsilon = \mathrm{id}_{\mathrm{Site}}. \tag{1}
$$

Its third equation, `equivariant`, is the requirement itself:

$$
\pi \circ \rho = \varepsilon \circ \pi. \tag{2}
$$

Equivalently, the square in (3) is a [commutative
diagram](https://en.wikipedia.org/wiki/Commutative_diagram): renaming an
analysis and then choosing its site (across, then down) gives the same site as
choosing first and then renaming the site (down, then across).

$$
\begin{array}{ccc}
\mathrm{Analysis} & \xrightarrow{\quad \rho \quad} & \mathrm{Analysis} \\
{\scriptstyle \pi} \downarrow & & \downarrow {\scriptstyle \pi} \\
\mathrm{Site} & \xrightarrow{\quad \varepsilon \quad} & \mathrm{Site}
\end{array}
\tag{3}
$$

By (1), each renaming is an [action](https://en.wikipedia.org/wiki/Group_action)
of the two-element group on its sort, and (2) says that $\pi$ is an
[equivariant map](https://en.wikipedia.org/wiki/Equivariant_map) between the
two actions. Two consequences follow. First, applying $\varepsilon$ to both
sides of (2) and using (1) gives $\pi = \varepsilon \circ \pi \circ \rho$: the
preference of an analysis can be recovered from the preference of its renamed
counterpart. Second, wherever $\varepsilon$ moves a site, the preference cannot
ignore the renaming. If $\varepsilon(\pi(x)) \neq \pi(x)$, then by (2)

$$
\pi(\rho(x)) \neq \pi(x), \tag{4}
$$

and so a measure that always answers with the same site violates (2) unless
that site is fixed by $\varepsilon$. A test of (2) at such an $x$ thus cannot
be passed by a measure that is insensitive to its input.

## Ranked agendas

A parser does not usually store a preference as such: it keeps an agenda of
candidates in some order, and the preferred candidate is the first. The theory
`Ranked` describes this arrangement with sorts $\mathrm{Agenda}$ and
$\mathrm{Candidate}$, renamings of each, and an operation `first_candidate`,
subject to equations of the same form as (1) and (2).

The [view](https://quivers.dev/reference/qvr/theories/) `ranking_preference`
is a translation $v$ from `Preference` to `Ranked`. It sends each sort and
operation of the first theory to a sort or operation of the second:
$\mathrm{Analysis}$ to $\mathrm{Agenda}$, $\mathrm{Site}$ to
$\mathrm{Candidate}$, $\rho$ to `rename_agenda`, $\varepsilon$ to
`rename_candidate`, and $\pi$ to `first_candidate`. Quivers accepts a view
only if the image of every equation of its domain holds in its codomain, and
here the images of (1) and (2) are the three equations that `Ranked` declares.
The view thus records that an agenda whose first candidate is renamed along
with the agenda is one way of having a preference in the sense of (2).

Of the declarations below, only `Preference` is exported. `Ranked`, the view,
and the finite model of the next section are fixtures of this module.

```qvr
export theory Preference
    sorts Analysis, Site
    operations
        relabel : Analysis -> Analysis
        exchange : Site -> Site
        prefer : Analysis -> Site
    equations
        restore_analysis : relabel(relabel(x)) = x
        restore_site : exchange(exchange(y)) = y
        equivariant : prefer(relabel(x)) = exchange(prefer(x))

theory Ranked
    sorts Agenda, Candidate
    operations
        rename_agenda : Agenda -> Agenda
        rename_candidate : Candidate -> Candidate
        first_candidate : Agenda -> Candidate
    equations
        restore_agenda : rename_agenda(rename_agenda(x)) = x
        restore_candidate : rename_candidate(rename_candidate(y)) = y
        ranking_renames : first_candidate(rename_agenda(x)) = rename_candidate(first_candidate(x))

view ranking_preference : Preference -> Ranked
    Analysis => Agenda
    Site => Candidate
    relabel => rename_agenda
    exchange => rename_candidate
    prefer => first_candidate
```

## A finite agenda

An instance of (2) requires a model. The type `Ref` has the two sites, `SiteA`
and `SiteB`, which `rename_ref` exchanges. The type `Queue` has four agendas,
each determined by which site comes first and by whether a cache is cold or
warm:

$$
\mathrm{Queue} \cong \mathrm{Ref} \times \lbrace \mathrm{cold}, \mathrm{warm} \rbrace. \tag{5}
$$

In what follows, $\varepsilon$ stands for `rename_ref`, $\rho$ for
`rename_queue`, and $\pi$ for `first`. Under the correspondence in (5),
renaming an agenda exchanges the site and leaves the cache alone, and the
first candidate is the site:

$$
\rho(s, c) = (\varepsilon(s), c), \qquad \pi(s, c) = s. \tag{6}
$$

Equation (2) then holds by calculation, since both $\pi(\rho(s, c))$ and
$\varepsilon(\pi(s, c))$ equal $\varepsilon(s)$. The cache is present so that
the model is not a copy of $\mathrm{Ref}$: it stands for whatever else a
parser state contains that a renaming of sites must leave untouched, and it
gives each site two agendas on which the equation can fail independently.

The declaration `model CacheAgenda of Ranked` asks Quivers to confirm this
calculation. For a model whose sorts are finite types, the checker runs each
operation on every argument and checks each equation of the theory at every
assignment of its variables, which here means the four agendas for the two
equations on agendas and the two sites for the equation on sites.

`CachePreference` is then the
[reduct](https://en.wikipedia.org/wiki/Reduct) of `CacheAgenda` along the
view. In general, the reduct of a model $M$ of `Ranked` along $v$ is the model
of `Preference` that interprets each symbol by the interpretation of its
image,

$$
(M|_v)(X) = M(v(X)), \tag{7}
$$

and so `CachePreference` interprets $\mathrm{Analysis}$ as `Queue`,
$\mathrm{Site}$ as `Ref`, and the choice of a site as `first`. The reduct is
thus a model of the preference theory that restates no equation. The code
below declares the two types, the three functions, and the two models.

```qvr
family Queue : Type deriving (Eq)
    constructor ACold : Queue
    constructor AWarm : Queue
    constructor BCold : Queue
    constructor BWarm : Queue

family Ref : Type deriving (Eq)
    constructor SiteA : Ref
    constructor SiteB : Ref

# The model and the folds of `PreferenceTerms` below name these operations
# through the one module, so the operations the model check establishes are
# the ones the folds evaluate.
module Cache
    export define rename_queue(q : Queue) : Queue !{} =
        case q
            ACold =>
                return BCold
            AWarm =>
                return BWarm
            BCold =>
                return ACold
            BWarm =>
                return AWarm

    export define rename_ref(r : Ref) : Ref !{} =
        case r
            SiteA =>
                return SiteB
            SiteB =>
                return SiteA

    export define first(q : Queue) : Ref !{} =
        case q
            ACold | AWarm =>
                return SiteA
            BCold | BWarm =>
                return SiteB

model CacheAgenda of Ranked
    Agenda = Queue
    Candidate = Ref
    rename_agenda = Cache.rename_queue
    rename_candidate = Cache.rename_ref
    first_candidate = Cache.first

model CachePreference = reduct CacheAgenda along ranking_preference
```

## Expressions for the two orders of operation

The model check establishes (2) for three particular functions. A measure in
a study is instead assembled from parts, as an
[expression](expressions.qvr.md), and the question for such a measure is
whether the assembled term respects (2). Answering it requires the two paths
around the square in (3) as terms.

The family `Arrow` is a language of such terms. Its types are indexed by a
source and a target *sort*, where a sort is the sort of states, the sort of
sites, or a pair of sorts:

$$
k ::= \mathrm{AState} \mid \mathrm{ASite} \mid \mathrm{Together}(k, k). \tag{8}
$$

There are three generators, one for each operation of the theory
(`ReadPreference` from states to sites, `RenameState` on states, and
`RenameSite` on sites), together with an identity at each sort, sequential
composition `Then`, and `Pair`, which sends one input down two terms. Since
the sorts are indices of the type, a term that renamed a site and then tried
to read a preference from it would not be well typed.

Each sort has a type of values,

$$
\mathrm{Val}(\mathrm{AState}) = \mathrm{Queue}, \qquad \mathrm{Val}(\mathrm{ASite}) = \mathrm{Ref}, \qquad \mathrm{Val}(\mathrm{Together}(j, k)) = \mathrm{Val}(j) \times \mathrm{Val}(k), \tag{9}
$$

and `evaluate` sends a term $t : \mathrm{Arrow}(i, j)$ to a function
$⟦t⟧ : \mathrm{Val}(i) \to \mathrm{Val}(j)$ by recursion on the term, with
the three generators interpreted by the functions of (6):

$$
\begin{aligned}
⟦\mathrm{Identity}⟧(x) &= x & ⟦\mathrm{ReadPreference}⟧(q) &= \pi(q) \\
⟦\mathrm{RenameState}⟧(q) &= \rho(q) & ⟦\mathrm{RenameSite}⟧(r) &= \varepsilon(r) \\
⟦\mathrm{Then}(s, t)⟧(x) &= ⟦t⟧\bigl(⟦s⟧(x)\bigr) & ⟦\mathrm{Pair}(s, t)⟧(x) &= \bigl(⟦s⟧(x),\ ⟦t⟧(x)\bigr).
\end{aligned}
\tag{10}
$$

The result type of `evaluate` depends on the indices of the term, which the
`case` expression states in its motive.

The two paths around (3) are the terms
$\mathrm{Then}(\mathrm{RenameState}, \mathrm{ReadPreference})$ and
$\mathrm{Then}(\mathrm{ReadPreference}, \mathrm{RenameSite})$. Pairing them
gives one term of type
$\mathrm{Arrow}(\mathrm{AState}, \mathrm{Together}(\mathrm{ASite}, \mathrm{ASite}))$
whose value on an agenda $q$ is, by (10),

$$
\bigl(\pi(\rho(q)),\ \varepsilon(\pi(q))\bigr), \tag{11}
$$

and (2) holds at $q$ just in case the two components of (11) are equal. The
code below declares the sorts, the terms, their values, and `evaluate`.

```qvr
syntax PreferenceTerms
    sorts
        Analysis : object
        Site : object
    constructors
        Given : -> Analysis
        Relabel : Analysis -> Analysis
        Exchange : Site -> Site
        Prefer : Analysis -> Site

deriving (Fold) for PreferenceTerms.Analysis

deriving (Fold) for PreferenceTerms.Site

define analysis(agenda : Queue, term : PreferenceTerms.Analysis) : Queue !{} =
    PreferenceTerms.Analysis.fold[Queue](given, relabel, term)
where
    define given(nothing : Unit) : Queue !{} =
        return agenda
    define relabel(inner : Queue) : Queue !{} =
        Cache.rename_queue(inner)

define site(agenda : Queue, term : PreferenceTerms.Site) : Ref !{} =
    PreferenceTerms.Site.fold[Ref](exchange, prefer, term)
where
    define exchange(inner : Ref) : Ref !{} =
        Cache.rename_ref(inner)
    define prefer(read : PreferenceTerms.Analysis) : Ref !{} =
        let reached <- analysis(agenda, read)
        Cache.first(reached)
```

## Tests

The property below evaluates the paired term on all four agendas, which it enumerates exhaustively, and requires the two components of (11) to be equal on each. Since `rename_ref` fixes neither site,
(4) applies everywhere, and so an evaluator in which reading the preference
ignored the renaming would fail on every agenda. Each site also comes first in
both a cold agenda and a warm one. An evaluator that renamed only the cold
agendas would thus pass on two of the four and fail on the other two.

This property and the model check of the previous section both establish (2) for
the same three functions, but they do so for different objects. The model
check concerns the functions as an interpretation of a theory, and the property concerns the composite that `evaluate` assembles from a term, including its treatment of `Then` and `Pair`. It supports (2) only for the one term it evaluates.

```qvr
define equivariant(agenda : Queue, term : PreferenceTerms.Analysis) : Bool !{} =
    let renamed_first <- site(agenda, Prefer(Relabel(term)))
    let first_renamed <- site(agenda, Exchange(Prefer(term)))
    Ref.eq(renamed_first, first_renamed)

define restores_analysis(agenda : Queue, term : PreferenceTerms.Analysis) : Bool !{} =
    let twice <- analysis(agenda, Relabel(Relabel(term)))
    let once <- analysis(agenda, term)
    Queue.eq(twice, once)

define restores_site(agenda : Queue, term : PreferenceTerms.Site) : Bool !{} =
    let twice <- site(agenda, Exchange(Exchange(term)))
    let once <- site(agenda, term)
    Ref.eq(twice, once)

property "reading a renamed preference commutes for every term, cache state and site" forall (agenda : Queue, term : PreferenceTerms.Analysis) =
    expect equivariant(agenda, term)

property "renaming an analysis twice restores it" forall (agenda : Queue, term : PreferenceTerms.Analysis) =
    expect restores_analysis(agenda, term)

property "exchanging a site twice restores it" forall (agenda : Queue, term : PreferenceTerms.Site) =
    expect restores_site(agenda, term)
```

The general [expression language](expressions.qvr.md) of the package differs
from `Arrow` in taking arbitrary named functions as atoms, where `Arrow` has
one generator for each operation of a theory. The sorts that index `Arrow`
play the role that the [horizon and domain](../state_measures.qvr.md#horizons)
play for views: each restricts which terms can be composed.

## References

- Frazier, L., & Fodor, J. D. (1978). The sausage machine: A new two-stage parsing model. *Cognition*, 6(4), 291–325. [doi:10.1016/0010-0277(78)90002-1](https://doi.org/10.1016/0010-0277%2878%2990002-1)
