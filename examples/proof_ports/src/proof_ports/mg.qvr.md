---
title: "Prefix recognition in a minimalist grammar"
description: "Run the minimalist grammar recognizer at each cut of an input, yielding one prefix report per word with its availability."
---

A parser can report, at each word of an input, whether the words received so far form a complete expression of the start category. A measure can enter a model of incremental comprehension only if it can be computed from the words received so far, and this verdict is among the simplest measures of a grammar that meet the condition. This module computes it for a [minimalist grammar](https://en.wikipedia.org/wiki/Minimalist_grammar) by running the recognizer of the [`mg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/mg) package, [`mg.recognizer`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/recognizer.qvr.md), at each cut of the input. The result is a list of [prefix reports](../../../../packages/parser_observers/src/parser_observers/runs.qvr.md), one for each input occurrence, each of which records the number of words that were available when it was computed.

The adapters of [`proof_ports`](../proof_ports.qvr.md) replay a completed proof, whereas this module observes a run under the prefix horizon. It passes a state, a transition, and a measure to [`scan`](../../../../packages/parser_observers/src/parser_observers/runs.qvr.md), and it uses the recognizer itself unchanged.

## The recognizer at each cut

Let the input be the occurrences $o_1, \ldots, o_n$ with words $w_1, \ldots, w_n$, and let a grammar $G$ consist of a rule set, a lexicon, and a start category. The state after $t$ words is the list of words received so far in reverse order,

$$
s_0 = (), \qquad s_t = \mathrm{extend}(s_{t-1}, w_t) = (w_t, w_{t-1}, \ldots, w_1). \tag{1}
$$

`scan` evaluates a measure on the pair of states on either side of each transition, which is a step view under the prefix horizon of [`state_measures`](../../../../packages/state_measures/src/state_measures.qvr.md). The measure `recognize` ignores the earlier state, restores the order of the later one, and passes the prefix to the recognizer:

$$
m(G; s_{t-1}, s_t) = \mathrm{recognize}_G(w_1 \cdots w_t) \in \lbrace \mathrm{Parsed}(d), \mathrm{Rejected}, \mathrm{Unsupported}, \mathrm{Incomplete}(e), \mathrm{Invalid}(e) \rbrace. \tag{2}
$$

Here $\mathrm{Parsed}(d)$ contains a derivation $d$ of the prefix from the start category. $\mathrm{Rejected}$ reports that the deductive search, in the sense of [Shieber, Schabes, & Pereira (1995)](https://doi.org/10.1016/0743-1066(95)00035-I), reached its closure without deriving a goal, and $\mathrm{Unsupported}$ reports a request outside the domain of the recognizer's rules. The remaining two outcomes each give a reason $e$: $\mathrm{Incomplete}(e)$ reports that a limit on items or work stopped the search before the closure was complete, and $\mathrm{Invalid}(e)$ reports a certificate that failed its check or has no proof tree. The report for cut $t$ is the triple

$$
r_t = \bigl(o_t, t, m(G; s_{t-1}, s_t)\bigr), \tag{3}
$$

in which the second component is the availability index. Since $s_t$ is a function of $w_1, \ldots, w_t$ alone, so is $r_t$. Two inputs that agree on their first $t$ words thus receive the same first $t$ reports, whatever follows.

There are two limits on what (2) measures. First, it asks whether the prefix is itself in the language of $G$, which is a different question from whether the prefix can be extended to a member. The word *sees* in the tests below begins a sentence of the grammar and is rejected, because a verb without its object is not an expression of category `v`. Second, the recognizer starts again from the lexicon at every cut, so a run over $n$ words performs $n$ independent recognitions and retains no chart between them. A measure of what a parser holds between words, such as the analyses still under consideration at a prefix, would need the parser's agenda as its state in place of the bare history in (1).

The module exports the record `Grammar`, which holds the three components of $G$, and `recognize_prefixes`, which returns the reports $r_1, \ldots, r_n$ of (3) for a grammar and a list of inputs. `recognize_prefixes` has no effects and returns one report for each input, so an empty input yields an empty list. The measure is registered under the name `mg.recognize_prefix`, with the grammar as its parameter in the sense of [`state_measures.weighted`](../../../../packages/state_measures/src/state_measures/weighted.qvr.md).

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

The fixture grammar has two entries: *sees*, which selects a `d` and has category `v`, and *Jo*, of category `d`. The start category is `v`. The test runs the grammar on *sees Jo* and on *sees different*, where *different* has no entry. At cut 1, the report should be $(\text{first}, 1, \mathrm{Rejected})$ for both inputs, which checks on this pair of inputs that $r_1$ does not depend on the second word. At cut 2 of *sees Jo*, the report should be $(\text{second}, 2, \mathrm{Parsed}(d))$ for some derivation $d$, and the test also requires that the run yield exactly two reports.

```qvr
define fixture(suffix : String) : D.List[O.Report[R.Recognition](M.Prefix)] !{} =
    let rules : G.Rules = {order = G.Structural, locality = G.UniqueAtMove, specifiers = G.Transparent, heads = false, covert = false, rightward = false}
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

[`proof_ports.study`](study.qvr.md) places the accepting report from this fixture on a trial clock and takes it through to four likelihoods. For measures of a derivation that $\mathrm{Parsed}(d)$ returns, see [`proof_ports.mg_memory`](mg_memory.qvr.md).

## References

- Shieber, S. M., Schabes, Y., & Pereira, F. C. N. (1995). Principles and implementation of deductive parsing. *The Journal of Logic Programming*, 24(1–2), 3–36. [doi:10.1016/0743-1066(95)00035-I](https://doi.org/10.1016/0743-1066(95)00035-I)
