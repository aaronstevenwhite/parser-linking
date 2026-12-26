---
title: "Two grammars on one clock"
description: "An MG recognizer and a TLG prover run in one timed task and compared under fixed, feedback and masked schedules."
---

Two parsers for different grammars should be comparable in a task whose input depends on what the parser does. In many experiments, what a participant receives next depends on what the participant has done, as when a self-paced reading display advances only after a keypress. A parser model of such a task has to run in elapsed time and act on the input schedule, and two grammars can be compared in it only if both receive the same inputs at the same times. This module runs a Minimalist Grammar (MG) recognizer and a type-logical grammar (TLG) prover in one such [timed task](../../../../packages/parser_observers/src/parser_observers/timed.qvr.md).

The two parsers represent the input differently. The MG recognizer keeps the words received and searches for a derivation of them. The TLG prover keeps a structure of categories, in which *sees* has the category $v/d$ and *Jo* the category $d$, and it searches for a proof in the nonassociative Lambek calculus. Both report whether the words so far form an expression of category `v`, as a `Verdict` that is `Accepted`, `Rejected`, or `Undetermined` when the search returns neither answer.

The word *sees* is available from the start, at time 0. Its arrival schedules a deadline one second later, at which the parser reads the prefix and, if the verdict is `Rejected`, issues a request for another word. The following table gives the three versions of the task, which are the constructors of `Schedule`, with the time at which *Jo* becomes available and the expected result of a read at 2 seconds.

| Version | When *Jo* becomes available | Result at 2 seconds |
|---|---|---|
| fixed | at 1.25 seconds, regardless of the request | *sees Jo* is accepted |
| feedback | 0.25 seconds after the request | *sees Jo* is accepted |
| masked | never | *sees* is not accepted |

In every version, only *sees* is available at 1 second, it is not accepted, and the request is issued. The versions differ in what the environment does with the request: the fixed schedule delivers *Jo* at a time set in advance, the feedback schedule delivers it in response, and the masked schedule ignores the request.

`mg_observation` and `tlg_observation` run the task for one parser under a given schedule. Each queries the run at 1 and at 2 seconds, with a budget of four events per query, and returns an `Observation` that records the number of available words and the verdict at each query, together with whether exactly one request was issued and was issued at 1 second. Each returns the `Problem` of `parser_observers.timed` in `D.Err` if the run cannot be started, offered its inputs, or queried.

```qvr
import categorial as C
import mg.chains as G
import mg.derivations as MG
import mg.recognizer as R
import parser_observers.timed as O
import state_measures as M
import std.data as D
import std.semiring
import tlg.chart as H
import tlg.proof as P
import tlg.structure as T

export family Refusal : Type deriving (Eq)
    constructor UnknownWord : String -> Refusal
    constructor UnsupportedGrammar : Refusal
    constructor InvalidProblem : Refusal

export family Verdict : Type deriving (Eq)
    constructor Accepted : Verdict
    constructor Rejected : Verdict
    constructor Undetermined : Verdict
    constructor Withheld : Refusal -> Verdict

family Deadline : Type
    constructor RequestDeadline : Deadline

family Request : Type
    constructor RequestNext : Request

export family Schedule : Type
    constructor Fixed : Schedule
    constructor Feedback : Schedule
    constructor Masked : Schedule

#! The antecedents that the words read so far allow, one for each choice of
#! lexical entries, or the first word that the lexicon does not list.
family Antecedent : Type
    constructor Hypotheses : D.List[T.Structure] -> Antecedent
    constructor Unlisted : String -> Antecedent

object Token : FinSet 1

#! The categories of the TLG lexicon, over the sequent chart of `tlg.chart`.
deduction signature Vocabulary
    extends H.Sequents
    atoms v, d

lexicon Words for Vocabulary
    atoms sees_lf, jo_lf
    "sees" : Lex(Fwd(v, d)) = sees_lf
    "Jo" : Lex(d) = jo_lf

#! The chart of one word under `Words`: its items include a span over each
#! lexical entry of the word, and over none when the lexicon does not list it.
deduction Lookup[W = std.semiring.Boolean] : Token -> Token [start=v]
    extends Vocabulary
    lexicon Words

#! What a term of the lookup chart denotes: a category, a lexical entry of a
#! category, a listed entry (a span over a lexical entry), or none of these.
family Reading : Type
    constructor Category : C.Category -> Reading
    constructor Entry : C.Category -> Reading
    constructor Listed : C.Category -> Reading
    constructor Other : Reading

define category_of(reading : Reading) : D.Option[C.Category] !{} =
    case reading
        Category(category) =>
            return D.Some(category)
        Entry(_) | Listed(_) | Other =>
            return D.None

define slash(direction : C.Direction, x : Lookup.Item, y : Lookup.Item) : Reading !{} =
    let result <- read_term(x)
    let argument <- read_term(y)
    let left <- category_of(result)
    let right <- category_of(argument)
    case (left, right)
        (D.Some(a), D.Some(b)) =>
            let category <- C.slash(direction, C.Plain, a, b)
            return Category(category)
        (D.Some(_), D.None) =>
            return Other
        (D.None, _) =>
            return Other

define read_term(term : Lookup.Item) : Reading !{} =
    case term
        Lookup.v =>
            return Category(C.Atom("v"))
        Lookup.d =>
            return Category(C.Atom("d"))
        Lookup.Fwd(x, y) =>
            slash(C.Right, x, y)
        Lookup.Lex(x) =>
            let inner <- read_term(x)
            case inner
                Category(category) =>
                    return Entry(category)
                Entry(_) | Listed(_) | Other =>
                    return Other
        Lookup.span(_, _, x) =>
            let inner <- read_term(x)
            case inner
                Entry(category) =>
                    return Listed(category)
                Category(_) | Listed(_) | Other =>
                    return Other
        Lookup.S | Lookup.plain | Lookup.Bwd(_, _) | Lookup.bracket | Lookup.sees_lf | Lookup.jo_lf =>
            return Other
        Lookup.hyp(_) | Lookup.node(_) =>
            return Other
        Lookup.need(_, _) | Lookup.done(_, _) | Lookup.rewrite(_, _) =>
            return Other
        Lookup.input(_, _, _) | Lookup.fork(_, _, _) =>
            return Other
        Lookup.via(_, _, _, _) | Lookup.argument(_, _, _, _) =>
            return Other
        Lookup.both(_, _, _, _, _, _) =>
            return Other

#! The categories that the lexicon lists for a word, read from its chart.
define entries(word : String) : D.List[C.Category] !{} =
    let tokens : String[Fin 1] = [word]
    let items <- Lookup.closure(tokens, Lookup.weighted_nil)
    Lookup.WeightedItems.fold[D.List[C.Category]](none, listed, items)
where
    define none(u : Unit) : D.List[C.Category] !{} =
        return D.Nil

    define listed(entry : Lookup.Item * Bool * D.List[C.Category]) : D.List[C.Category] !{} =
        let (item, held, rest) = entry
        let reading <- read_term(item)
        case reading
            Listed(category) =>
                return D.Cons(category, rest)
            Category(_) | Entry(_) | Other =>
                return rest

export record Observation {early_words : Int, early : Verdict, late_words : Int, late : Verdict, requested : Bool}

define mg_step(history : D.List[String], word : String) : D.List[String] !{} =
    return D.Cons(word, history)

define mg_read(view : M.View[D.List[String], M.Prefix](M.Point)) : Verdict !{} =
    let M.At(origin) = view
    let M.AtPrefix(reversed) = origin
    let words <- D.reverse[String](reversed)
    let rules : G.Rules = {order = G.Structural, locality = G.UniqueAtMove, specifiers = G.Transparent, heads = false, covert = false, rightward = false}
    let verb = MG.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Cat("v", G.End)))
    let noun = MG.Item("Jo", G.Cat("d", G.End))
    let verdict <- R.recognize(rules, D.Cons(verb, D.Cons(noun, D.Nil)), "v", words)
    case verdict
        R.Parsed(_) =>
            return Accepted
        R.Rejected =>
            return Rejected
        R.Unsupported =>
            return Withheld(UnsupportedGrammar)
        R.Incomplete(_) =>
            return Undetermined
        R.Invalid(_) =>
            return Withheld(InvalidProblem)

#! Each antecedent followed by one hypothesis for each listed category.
define extended(categories : D.List[C.Category], structure : T.Structure) : D.List[T.Structure] !{} =
    D.List.map[C.Category, T.Structure](add, categories)
where
    define add(category : C.Category) : T.Structure !{} =
        T.comma(structure, T.Hyp(category))

define choices(structures : D.List[T.Structure], categories : D.List[C.Category]) : D.List[T.Structure] !{} =
    let each <- D.List.map[T.Structure, D.List[T.Structure]](extend, structures)
    D.concat[T.Structure](each)
where
    define extend(structure : T.Structure) : D.List[T.Structure] !{} =
        extended(categories, structure)

define tlg_step(prefix : Antecedent, word : String) : Antecedent !{} =
    case prefix
        Unlisted(first) =>
            return Unlisted(first)
        Hypotheses(structures) =>
            let categories <- entries(word)
            case categories
                D.Nil =>
                    return Unlisted(word)
                D.Cons(_, _) =>
                    let next <- choices(structures, categories)
                    return Hypotheses(next)

#! The verdict on one antecedent: whether it entails the goal category.
define verdict_of(structure : T.Structure) : Verdict !{} =
    let result <- P.prove(T.NL, T.Entails(structure, C.Atom("v")))
    case result
        P.Proved(_) =>
            return Accepted
        P.Refuted =>
            return Rejected
        P.Incomplete =>
            return Undetermined
        P.Invalid =>
            return Withheld(InvalidProblem)

#! Two verdicts on the same prefix under different lexical choices: a proof
#! under either accepts it, a refusal is kept, an undecided search outranks a
#! refutation, and the prefix is rejected only when both are refuted.
define either(left : Verdict, right : Verdict) : Verdict !{} =
    case (left, right)
        (Accepted, _) | (_, Accepted) =>
            return Accepted
        (Withheld(refusal), _) | (_, Withheld(refusal)) =>
            return Withheld(refusal)
        (Undetermined, _) | (_, Undetermined) =>
            return Undetermined
        (Rejected, Rejected) =>
            return Rejected

define tlg_read(view : M.View[Antecedent, M.Prefix](M.Point)) : Verdict !{} =
    let M.At(origin) = view
    let M.AtPrefix(prefix) = origin
    case prefix
        Unlisted(word) =>
            return Withheld(UnknownWord(word))
        Hypotheses(D.Nil) =>
            return Withheld(InvalidProblem)
        Hypotheses(D.Cons(first, rest)) =>
            let initial <- verdict_of(first)
            D.fold_left[T.Structure, Verdict](combine, initial, rest)
where
    define combine(sofar : Verdict, structure : T.Structure) : Verdict !{} =
        let next <- verdict_of(structure)
        either(sofar, next)

define route(schedule : Schedule, at : Real, request : Request) : O.Offer[Schedule, String] !{} =
    case (schedule, request)
        (Feedback, RequestNext) =>
            let jo : O.Arrival[String] = O.Arrives(at + 0.25, {occurrence = "object", value = "Jo"})
            return {world = schedule, arrivals = D.Cons(jo, D.Nil)}
        (Fixed | Masked, RequestNext) =>
            return {world = schedule, arrivals = D.Nil}

define observer[S : Type](advance : S * String -> S !{}, read : M.Measure[S, Verdict, M.Prefix, M.Point]) : O.Model[S, String, Deadline, Request, Schedule] !{} =
    return {flow = stationary, step = on_event, route = route}
where
    define stationary(state : S, elapsed : Real) : S !{} =
        return state

    define on_event(state : S, at : Real, event : O.Event[String, Deadline]) : O.Transition[S, Deadline, Request] !{} =
        case event
            O.Input(input) =>
                let next <- advance(state, input.value)
                if input.value == "sees" then
                    let commands = D.Cons(O.Schedule("request", at + 1.0, RequestDeadline), D.Nil)
                    return {state = next, commands = commands, actions = D.Nil}
                else
                    return {state = next, commands = D.Nil, actions = D.Nil}
            O.Timer(_, RequestDeadline) =>
                let verdict <- read(M.At(M.AtPrefix(state)))
                case verdict
                    Rejected =>
                        return {state = state, commands = D.Nil, actions = D.Cons(RequestNext, D.Nil)}
                    Accepted | Undetermined | Withheld(_) =>
                        return {state = state, commands = D.Nil, actions = D.Nil}

define arrivals(schedule : Schedule) : D.List[O.Arrival[String]] !{} =
    let sees : O.Arrival[String] = O.Arrives(0.0, {occurrence = "verb", value = "sees"})
    case schedule
        Fixed =>
            let jo : O.Arrival[String] = O.Arrives(1.25, {occurrence = "object", value = "Jo"})
            return D.Cons(sees, D.Cons(jo, D.Nil))
        Feedback | Masked =>
            return D.Cons(sees, D.Nil)

define observed[S : Type](initial : S, advance : S * String -> S !{}, read : M.Measure[S, Verdict, M.Prefix, M.Point], schedule : Schedule) : D.Result[O.Problem, Observation] !{} =
    let model <- observer[S](advance, read)
    let planned <- arrivals(schedule)
    let started <- O.start[S, String, Deadline, Request, Schedule](0.0, initial, schedule)
    case started
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(run) =>
            let offered <- O.offer[S, String, Deadline, Request, Schedule](run, planned)
            case offered
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(ready) =>
                    let early <- O.query[S, String, Deadline, Request, Schedule, Verdict](model, ready, 1.0, 4, read)
                    case early
                        D.Err(problem) =>
                            return D.Err(problem)
                        D.Ok((continued, O.AtQuery(_, early_words, early_value))) =>
                            let late <- O.query[S, String, Deadline, Request, Schedule, Verdict](model, continued, 2.0, 4, read)
                            case late
                                D.Err(problem) =>
                                    return D.Err(problem)
                                D.Ok((finished, O.AtQuery(_, late_words, late_value))) =>
                                    let issued <- O.actions[S, String, Deadline, Request, Schedule](finished)
                                    let sent <- requested(issued)
                                    return D.Ok({early_words = early_words, early = early_value, late_words = late_words, late = late_value, requested = sent})

define requested(actions : D.List[O.Action[Request]]) : Bool !{} =
    case actions
        D.Cons(O.Issued(time, RequestNext), D.Nil) =>
            return time == 1.0
        _ =>
            return false

export define mg_observation(schedule : Schedule) : D.Result[O.Problem, Observation] !{} =
    observed[D.List[String]](D.Nil, mg_step, mg_read, schedule)

export define tlg_observation(schedule : Schedule) : D.Result[O.Problem, Observation] !{} =
    observed[Antecedent](Hypotheses(D.Cons(T.Empty, D.Nil)), tlg_step, tlg_read, schedule)

define workflow(schedule : Schedule, last_count : Int, last : Verdict) : Bool !{} =
    let mg <- mg_observation(schedule)
    let tlg <- tlg_observation(schedule)
    case (mg, tlg)
        (D.Ok(left), D.Ok(right)) =>
            let first <- prefix_matches(left, last_count, last)
            let second <- prefix_matches(right, last_count, last)
            return first && second
        _ =>
            return false

define prefix_matches(outcome : Observation, last_count : Int, last : Verdict) : Bool !{} =
    let early <- Verdict.eq(outcome.early, Rejected)
    let late <- Verdict.eq(outcome.late, last)
    return outcome.early_words == 1 && outcome.late_words == last_count && early && late && outcome.requested

test "the MG and TLG recognize the same prefix under fixed and feedback schedules" [numbers=float64] =
    expect workflow(Fixed, 2, Accepted)
    expect workflow(Feedback, 2, Accepted)

test "the same issued request can leave the object unavailable to either parser" [numbers=float64] =
    expect workflow(Masked, 1, Rejected)

define tlg_verdict(prefix : Antecedent) : Verdict !{} =
    tlg_read(M.At(M.AtPrefix(prefix)))

define unknown_word() : Bool !{} =
    let after <- tlg_step(Hypotheses(D.Cons(T.Empty, D.Nil)), "Kim")
    let later <- tlg_step(after, "sees")
    let verdict <- tlg_verdict(later)
    Verdict.eq(verdict, Withheld(UnknownWord("Kim")))

define empty_goal() : Bool !{} =
    let verdict <- tlg_verdict(Hypotheses(D.Cons(T.Empty, D.Nil)))
    Verdict.eq(verdict, Withheld(InvalidProblem))

test "an unlisted word is refused by name and not rejected" =
    expect unknown_word()

test "a prover problem without hypotheses is refused as invalid" =
    expect empty_goal()

test "the lexicon lists each word's categories and nothing for an unlisted word" =
    expect entries("sees") == D.Cons(C.Forward(C.Plain, C.Atom("v"), C.Atom("d")), D.Nil)
    expect entries("Jo") == D.Cons(C.Atom("d"), D.Nil)
    expect entries("Kim") == D.Nil

# A prefix with two lexical choices is accepted when either choice derives the
# goal and rejected only when both are refuted.
define two_choices(first : C.Category, second : C.Category) : Verdict !{} =
    tlg_verdict(Hypotheses(D.Cons(T.Hyp(first), D.Cons(T.Hyp(second), D.Nil))))

test "a prefix is accepted under either lexical choice that derives the goal" =
    expect two_choices(C.Atom("d"), C.Atom("v")) == Accepted
    expect two_choices(C.Atom("v"), C.Atom("d")) == Accepted
    expect two_choices(C.Atom("d"), C.Atom("d")) == Rejected

# The recognizer returns `Unsupported` for a grammar outside its fragment and
# for an empty token, which the fixed grammar of `mg_read` does not rule out.
define empty_token() : Bool !{} =
    let verdict <- mg_read(M.At(M.AtPrefix(D.Cons("", D.Nil))))
    Verdict.eq(verdict, Withheld(UnsupportedGrammar))

test "an empty token is withheld and not rejected" =
    expect empty_token()

define withhold(view : M.View[D.List[String], M.Prefix](M.Point)) : Verdict !{} =
    return Withheld(InvalidProblem)

define withheld_requests_nothing() : Bool !{} =
    let outcome <- observed[D.List[String]](D.Nil, mg_step, withhold, Masked)
    case outcome
        D.Ok(seen) =>
            return not seen.requested
        D.Err(_) =>
            return false

test "a withheld verdict requests no further word" [numbers=float64] =
    expect withheld_requests_nothing()
```

Each test requires, for both parsers, one available word and a rejection at 1 second, the stated number of available words and verdict at 2 seconds, and a single request at 1 second. The first test expects two words and an acceptance under the fixed and the feedback schedules, and the second expects one word and a rejection under the masked schedule. The two parsers thus agree on these values in all three versions of this two-word task, which is the extent of the comparison that the tests support.
