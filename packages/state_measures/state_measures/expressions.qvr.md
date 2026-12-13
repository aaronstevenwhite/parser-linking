# Expressions over observations

An `Atom` pairs a name with a pure function. In `Compose`, an intermediate type
links the first expression's result to the second expression's input.
`Combine` applies two expressions to the same input and passes their results
to a function.

`run` evaluates the expression. `operations` records the names of the operations
in evaluation order, including names that occur more than once.

```qvr
import std.data as D

export family Expr[A : Type, B : Type] : Type
    constructor Atom : String * (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M] * Expr[M, B] -> Expr[A, B]
    constructor Combine[L : Type, R : Type] : Expr[A, L] * Expr[A, R] * String * (L * R -> B !{}) -> Expr[A, B]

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

export define operations[A : Type, B : Type](term : Expr[A, B]) : D.List[String] !{} =
    case term
        Atom(name, _) =>
            return D.Cons(name, D.Nil)
        Compose[M](left, right) =>
            let a <- operations[A, M](left)
            let b <- operations[M, B](right)
            D.append[String](a, b)
        Combine[L, R](left, right, name, _) =>
            let a <- operations[A, L](left)
            let b <- operations[A, R](right)
            let tail <- D.append[String](b, D.Cons(name, D.Nil))
            D.append[String](a, tail)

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

Suppose a parser state lists *object* and *subject* as candidate referents. We
read that list and check whether it contains *subject*. The test checks the
returned list and Boolean together, then checks that the operation list contains
both uses of `eligible`, one for each component of the pair.

```qvr
record Binding {candidates : D.List[String]}

define eligible(x : Binding) : D.List[String] !{} =
    return x.candidates

define contains_subject(xs : D.List[String]) : Bool !{} =
    case xs
        D.Nil =>
            return false
        D.Cons(first, rest) =>
            if first == "subject" then
                return true
            else
                contains_subject(rest)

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
```
