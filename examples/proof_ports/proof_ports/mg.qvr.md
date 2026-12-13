# Prefix recognition in a minimalist grammar

At each cut we ask whether the words received so far form a complete
expression of the start category. The state stores the words in reverse
order as they arrive. The adapter restores their order and runs
`mg.recognizer` on that prefix, recording its verdict for the occurrence
that triggered the call.

```qvr
import mg.chains as G
import mg.derivations as T
import mg.recognizer as R
import parser_observers.runs as O
import state_measures as M
import state_measures.expressions as E
import state_measures.weighted as W
import std.data as D

export record Grammar {rules : G.Rules, lexicon : D.List[T.Entry], start : String}

# This asks whether each observed prefix is itself a sentence in the grammar.
# It runs the recognizer again over the available tokens at each cut.
export define recognize_prefixes(
    grammar : Grammar, inputs : D.List[O.Input[String]],
) : D.List[O.Report[R.Recognition](M.Prefix)] !{} =
    let measure : W.Parameterized[Grammar, M.View[D.List[String], M.Prefix](M.Step), R.Recognition] = E.Atom("mg.recognize_prefix", recognize)
    O.scan[D.List[String], String, Grammar, R.Recognition](D.Nil, extend, measure, grammar, inputs)

define extend(history : D.List[String], next : String) : D.List[String] !{} =
    return D.Cons(next, history)

define recognize(grammar : Grammar, view : M.View[D.List[String], M.Prefix](M.Step)) : R.Recognition !{} =
    let M.Adjacent(_, current) = view
    let M.AtPrefix(reversed) = current
    let tokens <- D.reverse[String](reversed)
    R.recognize(grammar.rules, grammar.lexicon, grammar.start, tokens)
```

## Tests

The verb *sees* requires an expression of category `d`, and *Jo* has that
category. At cut 1 the recognizer rejects *sees*, both when the next word
will be *Jo* and when it will be *different*. The full prefix *sees Jo*
is accepted at cut 2.

```qvr
define fixture(suffix : String) : D.List[O.Report[R.Recognition](M.Prefix)] !{} =
    let rules <- G.standard()
    let verb = T.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Cat("v", G.End)))
    let noun = T.Item("Jo", G.Cat("d", G.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let inputs = D.Cons({occurrence = "first", value = "sees"}, D.Cons({occurrence = "second", value = suffix}, D.Nil))
    recognize_prefixes({rules = rules, lexicon = lexicon, start = "v"}, inputs)

define first_result(suffix : String) : Bool !{} =
    let reports <- fixture(suffix)
    case reports
        D.Cons(O.PrefixReport(report), _) =>
            case report.value
                R.Rejected =>
                    return report.available == 1 && report.occurrence == "first"
                _ =>
                    return false
        D.Nil =>
            return false

define second_result() : Bool !{} =
    let reports <- fixture("Jo")
    case reports
        D.Cons(_, D.Cons(O.PrefixReport(report), D.Nil)) =>
            case report.value
                R.Parsed(_) =>
                    return report.available == 2 && report.occurrence == "second"
                _ =>
                    return false
        _ =>
            return false

test "the real MG recognizer derives the accepted prefix without seeing future input" =
    expect first_result("Jo")
    expect first_result("different")
    expect second_result()
```
