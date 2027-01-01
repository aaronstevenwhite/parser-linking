---
title: "Expressions over observations"
description: "Typed expressions that compute a predictor and also list, in calling order, the named operations it was built from."
---

A study may need to know which observations a predictor was built from. A [measure](../state_measures.qvr.md#measures) is a function, and a function
can only be applied. Once two measures have been composed, nothing in the
result records that one of them read the candidate antecedents of a pronoun
and the other tested that list for a subject. Such a study thus needs a
second representation of the predictor, and that representation should be derived from the same object
as the function that was run.

This module provides one syntax with two interpretations. A *typed expression*
is a term that names the functions it contains. Its *denotation* is the
function it computes, and its *record of operations* lists the names in the
order in which the denotation evaluates them. Since both interpretations are
defined by recursion on the same term, the record describes the function by
construction.

## Typed expressions

An expression from $A$ to $B$ is built by three constructors: an *atom* pairs
a name $n$ with a pure function; a *composite* joins two expressions through
an intermediate type $M$; and a *combination* applies two expressions to the
same input and passes their values to a named function $j$. The typing rules
are as follows, where $n$ ranges over strings.

$$
\begin{gathered}
\frac{f : A \to B}{\mathrm{Atom}(n, f) : \mathrm{Expr}(A, B)}
\qquad
\frac{s : \mathrm{Expr}(A, M) \quad t : \mathrm{Expr}(M, B)}{\mathrm{Compose}(s, t) : \mathrm{Expr}(A, B)}
\\
\frac{s : \mathrm{Expr}(A, L) \quad t : \mathrm{Expr}(A, R) \quad j : L \times R \to B}{\mathrm{Combine}(s, t, n, j) : \mathrm{Expr}(A, B)}
\end{gathered}
\tag{1}
$$

The types $M$, $L$, and $R$ in (1) do not appear in the type of the
conclusion. In the code they are parameters of the constructors `Compose` and
`Combine`, and a `case` on an expression binds them again in each branch
([indexed case
analysis](https://quivers.dev/reference/qvr/types-and-indexed-families/)), so
that the two halves of a composite can be evaluated at the type on which they
agree. Neither $A$ nor $B$ need be numeric: an expression may return a list, a
Boolean, or a pair of the two, as the first test below does.

Every function stored in an expression has the empty
[effect row](https://quivers.dev/reference/qvr/effects-and-handlers/) `!{}`.
The type checker enforces the rules in (1). It does not check that a name
describes the function it is paired with, or that two atoms with one name
hold the same function, and so the names are the responsibility of whoever
builds the term. The family `Expr` is declared as follows.

```qvr
import std.data as D

export family Expr[A : Type, B : Type] : Type deriving (Fold)
    constructor Atom : String, (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M], Expr[M, B] -> Expr[A, B]
    constructor Combine[L : Type, R : Type] : Expr[A, L], Expr[A, R], String, (L * R -> B !{}) -> Expr[A, B]
```

## Denotation

The denotation $⟦t⟧ : A \to B$ of an expression $t : \mathrm{Expr}(A, B)$
is defined by recursion on $t$ in (2), following the usual practice of
[denotational semantics](https://en.wikipedia.org/wiki/Denotational_semantics).

$$
\begin{aligned}
⟦\mathrm{Atom}(n, f)⟧(x) &= f(x) \\
⟦\mathrm{Compose}(s, t)⟧(x) &= ⟦t⟧\bigl(⟦s⟧(x)\bigr) \\
⟦\mathrm{Combine}(s, t, n, j)⟧(x) &= j\bigl(⟦s⟧(x),\ ⟦t⟧(x)\bigr)
\end{aligned}
\tag{2}
$$

`run` implements (2), with `run(t, x)` computing $⟦t⟧(x)$. A composite
denotes the [composition](https://en.wikipedia.org/wiki/Function_composition)
of its parts in diagrammatic order, with the first argument applied first. A
combination evaluates its left expression before its right one and gives both
the same input $x$.

The module also defines two derived forms. `identity` is the atom named
`"identity"` whose function returns its argument, and `pair` is the
combination named `"pair"` whose function forms a tuple. Their denotations are
the identity function and the
[pairing](https://en.wikipedia.org/wiki/Product_%28category_theory%29) of two
functions:

$$
⟦\mathrm{identity}⟧(x) = x, \qquad ⟦\mathrm{pair}(s, t)⟧(x) = \bigl(⟦s⟧(x),\ ⟦t⟧(x)\bigr). \tag{3}
$$

`run` is total and pure. It is defined by `case` on the term, since the
[derived fold](https://quivers.dev/reference/qvr/meta-and-deriving/) of
`Expr` computes a result of one type at every subterm, whereas the type of
the value that `run` returns differs from one subterm to the next. In the
`Compose` branch, for instance, the first recursive call returns a value of
type `M`, which the second call takes as its input, and the pattern
`Compose[M]` binds that type for both calls. The definition is as follows.

```qvr
export define run[A : Type, B : Type](term : Expr[A, B], x : A) : B !{} =
    case term
        Atom(_, f) =>
            f(x)
        Compose[M](left, right) =>
            let y <- run[A, M](left, x)
            run[M, B](right, y)
        Combine[L, R](left, right, _, join) =>
            let l <- run[A, L](left, x)
            let r <- run[A, R](right, x)
            join(l, r)
```

## The record of operations

The second interpretation sends an expression to a list of names, that is, to
an element of the [free monoid](https://en.wikipedia.org/wiki/Free_monoid) on
strings. With $\cdot$ for concatenation, it is defined in (4).

$$
\begin{aligned}
\mathrm{ops}(\mathrm{Atom}(n, f)) &= n \\
\mathrm{ops}(\mathrm{Compose}(s, t)) &= \mathrm{ops}(s) \cdot \mathrm{ops}(t) \\
\mathrm{ops}(\mathrm{Combine}(s, t, n, j)) &= \mathrm{ops}(s) \cdot \mathrm{ops}(t) \cdot n
\end{aligned}
\tag{4}
$$

`operations` implements (4). The order of the names in (4) is the order in
which (2) calls the corresponding functions: the first part of a composite
before the second, and the two parts of a combination, left before right,
before the function that joins them. The length of the record is the number of
`Atom` and `Combine` constructors in the term, and so it is the number of named
functions that one evaluation calls.

Two consequences of (4) concern the record. First, the
record counts occurrences: an expression that uses the same atom in two places
lists its name twice, and `run` evaluates it twice, since a term has no way to
share a subterm's value. Second, the record is finer than the denotation.
From (2) and (3), composing with the identity leaves the function unchanged,

$$
⟦\mathrm{Compose}(\mathrm{identity}, t)⟧ = ⟦t⟧, \tag{5}
$$

but the record of the left side begins with `"identity"` and that of the
right side does not. Expressions are thus compared as syntax, and two
expressions with different records may still compute the same function.

The record of every subterm is a list of names, whatever the input and
output types of that subterm. `operations` is thus the derived fold of
`Expr` at the result type `D.List[String]`, which takes one function for
each constructor. The function for `Compose` receives the records of the two
parts. Those for `Atom` and `Combine` each receive one value of the
constructor's generated family, `Atom.Fields` or `Combine.Fields`, which
holds the name and the stored function and, for `Combine`, the records of
the two parts.

The patterns `Atom.fields[X, Y]` and `Combine.fields[X, Y, L, R]` bind the
types at which the stored function is typed, though `operations` reads only
the name. The code below defines `operations` and the two derived forms.

```qvr
export define operations[A : Type, B : Type](term : Expr[A, B]) : D.List[String] !{} =
    Expr.fold[A, B, D.List[String]](atom, compose, combine, term)
where
    define atom(fields : Atom.Fields[D.List[String]]) : D.List[String] !{} =
        let Atom.fields[X, Y](name, _) = fields
        return D.Cons(name, D.Nil)
    define compose(left : D.List[String], right : D.List[String]) : D.List[String] !{} =
        D.append[String](left, right)
    define combine(fields : Combine.Fields[D.List[String]]) : D.List[String] !{} =
        let Combine.fields[X, Y, L, R](left, right, name, _) = fields
        let tail <- D.append[String](right, D.Cons(name, D.Nil))
        D.append[String](left, tail)

define unchanged[A : Type](x : A) : A !{} =
    return x

export define identity[A : Type]() : Expr[A, A] !{} =
    return Atom("identity", unchanged)

define together[L : Type, R : Type](left : L, right : R) : L * R !{} =
    return (left, right)

export define pair[A : Type, L : Type, R : Type](left : Expr[A, L], right : Expr[A, R]) : Expr[A, L * R] !{} =
    return Combine(left, right, "pair", together)
```

## Tests

Suppose that, on reaching a pronoun, a parser state lists *object* and
*subject* as the positions of its candidate antecedents. The atom `eligible`
reads that list, and the atom `contains_subject` tests whether a list contains
*subject*. With $e$ for the first atom and $c$ for the second, the expression
under test pairs the list with the result of the test:

$$
\mathrm{pair}\bigl(e,\ \mathrm{Compose}(e, c)\bigr). \tag{6}
$$

The first test checks both interpretations of (6) on one state. By (2) and
(3), its value on this state is the list paired with `true`. By (4), its
record is `eligible`, `eligible`, `contains_subject`, `pair`, with one entry
for each of the two occurrences of `eligible`. The values here are a list and
a Boolean, and so the test also exercises expressions at result types that are
not numeric.

The second test checks (5) on one input, and it checks that the two records
differ. Composing `contains_subject` with the identity leaves its value on the
list containing *subject* unchanged, while the record grows from one name to
two.

Two properties then check the correspondence between the order of the record
and the order of evaluation on generated terms. `build` reads a term off a
generated `Shape`, which is a lone atom, two shapes in series, or a fork of
two shapes, and it numbers the atoms and the joins in the order of the term.
Each atom appends its own name to the list it is given, and each join merges
the lists of its two parts and appends its own name. Running such a term on
an input list thus returns the input followed by the names in the order in
which their functions were called.

The first property requires that list to equal the input followed by the
record that `operations` returns. The second checks (5) on the same terms: composing with the identity leaves the value
unchanged and puts `"identity"` at the head of the record. Both properties
support their claims for the terms that `build` produces, in which every name
occurs once. The fixtures, the two tests, and the two properties are as
follows.

```qvr
record Binding {candidates : D.List[String]}

define eligible(x : Binding) : D.List[String] !{} =
    return x.candidates

define contains_subject(xs : D.List[String]) : Bool !{} =
    D.member[String](D.eq_string, "subject", xs)

define report() : Expr[Binding, D.List[String] * Bool] !{} =
    let candidates : Expr[Binding, D.List[String]] = Atom("eligible", eligible)
    let probe : Expr[D.List[String], Bool] = Atom("contains_subject", contains_subject)
    let query = Compose(candidates, probe)
    pair[Binding, D.List[String], Bool](candidates, query)

define answer() : Bool !{} =
    let term <- report()
    let names <- operations[Binding, D.List[String] * Bool](term)
    let a = D.Cons("object", D.Cons("subject", D.Nil))
    let result <- run[Binding, D.List[String] * Bool](term, {candidates = a})
    let expected = D.Cons("eligible", D.Cons("eligible", D.Cons("contains_subject", D.Cons("pair", D.Nil))))
    let same_names <- D.List.eq[String](D.eq_string, names, expected)
    let same_values <- D.List.eq[String](D.eq_string, result[0], a)
    return same_names && same_values && result[1]

test "one syntax supports execution and inspection at nonnumeric result types" =
    expect answer()

define padded() : Bool !{} =
    let probe : Expr[D.List[String], Bool] = Atom("contains_subject", contains_subject)
    let same <- identity[D.List[String]]()
    let longer = Compose(same, probe)
    let input = D.Cons("subject", D.Nil)
    let short_value <- run[D.List[String], Bool](probe, input)
    let long_value <- run[D.List[String], Bool](longer, input)
    let short_names <- operations[D.List[String], Bool](probe)
    let long_names <- operations[D.List[String], Bool](longer)
    let expected = D.Cons("identity", D.Cons("contains_subject", D.Nil))
    let one_name <- D.List.eq[String](D.eq_string, short_names, D.Cons("contains_subject", D.Nil))
    let two_names <- D.List.eq[String](D.eq_string, long_names, expected)
    return short_value && long_value && one_name && two_names

test "composing with the identity preserves the value and lengthens the record" =
    expect padded()

family Shape : Type deriving (Fold)
    constructor Lone : Shape
    constructor Serial : Shape, Shape -> Shape
    constructor Fork : Shape, Shape -> Shape

define label(index : Int) : String !{} =
    let digits <- D.show_int(index)
    D.append_string("a", digits)

define named_atom(name : String) : Expr[D.List[String], D.List[String]] !{} =
    return Atom(name, write)
where
    define write(trace : D.List[String]) : D.List[String] !{} =
        D.append[String](trace, D.Cons(name, D.Nil))

# The length of the longest common prefix: the count of leading positions at
# which the two lists agree.
define shared_prefix(left : D.List[String], right : D.List[String]) : Int !{} =
    let pairs <- D.zip[String, String](left, right)
    let counted <- D.fold_left[String * String, Int * Bool](agree, (0, true), pairs)
    return counted[0]
where
    define agree(sofar : Int * Bool, pair : String * String) : Int * Bool !{} =
        let (count, matching) = sofar
        let (a, b) = pair
        if matching && a == b then
            return (count + 1, true)
        else
            return (count, false)

define named_join(name : String, left : Expr[D.List[String], D.List[String]], right : Expr[D.List[String], D.List[String]]) : Expr[D.List[String], D.List[String]] !{} =
    return Combine(left, right, name, merge)
where
    define merge(first : D.List[String], second : D.List[String]) : D.List[String] !{} =
        let common <- shared_prefix(first, second)
        let later <- D.drop[String](common, second)
        let both <- D.append[String](first, later)
        D.append[String](both, D.Cons(name, D.Nil))

# Every atom and join appends its own name to the trace it is given. Atoms are
# numbered in the order of the term, so the two parts of a join begin with
# different names and their traces share exactly the input as a prefix.
# The fold of a shape is a function from the first free index to the built
# term and the next free index.
define build(shape : Shape, next : Int) : Expr[D.List[String], D.List[String]] * Int !{} =
    let numbered <- Shape.fold[Int -> Expr[D.List[String], D.List[String]] * Int !{}](lone, serial, fork, shape)
    numbered(next)
where
    define lone(nothing : Unit) : Int -> Expr[D.List[String], D.List[String]] * Int !{} =
        return start -> numbered_atom(start)
    define serial(first : Int -> Expr[D.List[String], D.List[String]] * Int !{}, second : Int -> Expr[D.List[String], D.List[String]] * Int !{}) : Int -> Expr[D.List[String], D.List[String]] * Int !{} =
        return start -> in_series(first, second, start)
    define fork(first : Int -> Expr[D.List[String], D.List[String]] * Int !{}, second : Int -> Expr[D.List[String], D.List[String]] * Int !{}) : Int -> Expr[D.List[String], D.List[String]] * Int !{} =
        return start -> joined_in_order(first, second, start)

define numbered_atom(start : Int) : Expr[D.List[String], D.List[String]] * Int !{} =
    let name <- label(start)
    let atom <- named_atom(name)
    return (atom, start + 1)

define in_series(
    first : Int -> Expr[D.List[String], D.List[String]] * Int !{},
    second : Int -> Expr[D.List[String], D.List[String]] * Int !{},
    start : Int,
) : Expr[D.List[String], D.List[String]] * Int !{} =
    let a <- first(start)
    let b <- second(a[1])
    return (Compose(a[0], b[0]), b[1])

define joined_in_order(
    first : Int -> Expr[D.List[String], D.List[String]] * Int !{},
    second : Int -> Expr[D.List[String], D.List[String]] * Int !{},
    start : Int,
) : Expr[D.List[String], D.List[String]] * Int !{} =
    let a <- first(start)
    let b <- second(a[1])
    let name <- label(b[1])
    let joined <- named_join(name, a[0], b[0])
    return (joined, b[1] + 1)

define evaluation_order(shape : Shape, input : D.List[String]) : Bool !{} =
    let built <- build(shape, 0)
    let names <- operations[D.List[String], D.List[String]](built[0])
    let trace <- run[D.List[String], D.List[String]](built[0], input)
    let expected <- D.append[String](input, names)
    D.List.eq[String](D.eq_string, trace, expected)

define left_identity(shape : Shape, input : D.List[String]) : Bool !{} =
    let built <- build(shape, 0)
    let same <- identity[D.List[String]]()
    let padded_term = Compose(same, built[0])
    let short_value <- run[D.List[String], D.List[String]](built[0], input)
    let long_value <- run[D.List[String], D.List[String]](padded_term, input)
    let short_names <- operations[D.List[String], D.List[String]](built[0])
    let long_names <- operations[D.List[String], D.List[String]](padded_term)
    let values <- D.List.eq[String](D.eq_string, short_value, long_value)
    let records <- D.List.eq[String](D.eq_string, long_names, D.Cons("identity", short_names))
    return values && records

property "evaluation calls the named functions in the order of the record" forall (shape : Shape, input : D.List[String]) =
    expect evaluation_order(shape, input)

property "composing with the identity keeps the value and prefixes the record" forall (shape : Shape, input : D.List[String]) =
    expect left_identity(shape, input)
```

An expression whose input is a product of parameters and a parser view is a
[parameterized observation](weighted.qvr.md), which an inference program can
evaluate at different parameter values. The [attachment
module](attachment.qvr.md) defines a second, smaller language of terms with
two sorts, and uses it to compare two orders of operation.
