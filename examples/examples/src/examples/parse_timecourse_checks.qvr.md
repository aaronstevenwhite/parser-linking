---
title: "Checks of the timecourse model"
description: "Tests of the response means, the proof listings and the response law of the timecourse model, and of its mixture density at a vertex of the simplex."
---

The [timecourse model](parse_timecourse.qvr.md) scores a recording under a mixture over the two bracketings of *we saw them*, and it states several of its steps by equations that the type checker does not establish. These are (i) the response means that (5) through (7) give for each bracketing; (ii) the assignment of each proof to the early or the late bracketing with the probability in (1); and (iii) the response law at a vertex of the simplex of preferences, where one bracketing has probability zero and the parser lists no proof of it.

This module tests each of these at fixed values, and it requires a refusal where a listing does not hold exactly one classified proof of each bracketing. The equation numbers up to (10) are those of the timecourse model, and (11) is the matrix of the [fitting module](parse_timecourse_fit.qvr.md). The module has no exports.

The following block imports the definitions under test.

```qvr
import std.data as D
import std.math as Math
import std.weights as W
import examples.parse_timecourse (Word, Anchor, Path, Tick, Attachment, Bracketing, Unattached, EarlyAttachment, LateAttachment, DoubleAttachment, Problem, MissingBracketing, RepeatedBracketing, UnclassifiedProof, Reading, ResponseLaw, reject, attach_early, attach_late, carry, readings, collect, alternatives, response_mean, bracketing_mass, bracketed_law)
```

## Response means and bracketings

The tests use the onsets, acquisition times, and planted coefficients of the fitting module, and all compare in 64-bit arithmetic. The first evaluates `response_mean` on the event vectors in (3) and compares the result with the means derived from (7) and the matrix (11) to within $10^{-9}$ at each acquisition time. Its third expectation requires the comparison to fail when the late event vector is paired with the early mean. This test covers (5) through (7) at these values.

The second test runs the deduction on *we saw them* at $\theta = (0.25, 0.75)$ and at $\theta = (0.6, 0.4)$ and passes its proofs through `alternatives`. It requires the early bracketing to have the events $(1, 0, 1)$, the late one to have $(0, 1, 1)$, and their probabilities to equal $\theta$ to within $10^{-12}$, as (1) and (3) state. The third test applies `collect` to hand-built readings: it accepts one early and one late reading in either order, and it requires `MissingBracketing` for an empty list and for a list with one bracketing, `RepeatedBracketing` for a second early or late reading, and `UnclassifiedProof` for a reading with no attachment or with two.

## The response law at a vertex

The next three tests run the program `law_definedness`, which builds the law of `bracketed_law` from a structural preference and a preference and reports whether the early probability and one late mean are finite, with the probability itself. With the structural listing at $(0.5, 0.5)$, the law is defined at the preferences $(0.25, 0.75)$ and $(0.999, 0.001)$ and at both vertices, where the early probability is 1 at $(1, 0)$ and 0 at $(0, 1)$.

With the structural listing read at a vertex, the listing lacks one bracketing, `collect` refuses it, and `bracketed_law` aborts. The third of these tests runs the program under the handler `outcome`, which answers `reject.abort` by returning its argument in `D.Err`. It requires `MissingBracketing` at both vertices and no such refusal at $(0.5, 0.5)$.

Two tests check the listings and their masses. The program `listing` counts the proofs that the parser lists and sums their masses: two proofs with masses $(0.25, 0.75)$ at that preference, and one proof with masses $(1, 0)$ or $(0, 1)$ at a vertex. The test of `bracketing_mass` on hand-built readings requires the mass of a bracketing to be the sum over its listed proofs, to be zero when none is listed, and an unclassified reading to be refused with `UnclassifiedProof`, which the test reads under the same handler.

## Log odds and the mixture density

The test of `logistic_law` forms the preference from a log odds $\ell$ as $(\sigma(\ell), \sigma(-\ell))$, with $\sigma$ the [logistic function](https://en.wikipedia.org/wiki/Logistic_function), as the driver does, and compares the probabilities and the eight means of the law at $\ell = 0$, $800$, and $-800$ to within $10^{-12}$. In 64-bit arithmetic $\sigma(800) = 1$ and $\sigma(-800) = 0$, so the last two cases are the vertices, and the means there equal those at $\ell = 0$. The test of `vertex_density` scores one four-sample window under the mixture (9) with noise scale 0.08, by running the program under `std.weights.weigh`. At a vertex and the mean of its own bracketing it requires the log density $-4 \log(0.08 \sqrt{2\pi})$ to within $10^{-9}$, and at $(0, 1)$ and the early mean it requires that value minus $d / (2 \cdot 0.08^2)$, with $d = 1.56^2 + 0.36^2 + 1.08^2$ the squared distance between the two means, to within $10^{-6}$.

The last test checks the rules of `bracketing` on five pairs: a completion keeps the attachment of whichever premise has one, and a second attachment gives `DoubleAttachment`. No test in this module runs `parse_response` or `simulate_response`, which the Python driver runs. The following block declares the tests.

```qvr
define near(observed : Real, expected : Real) : Bool !{} =
    return abs(observed - expected) < 1e-9

define planted_mean(events : Real[Fin 3], expected : Real[Fin Tick]) : Bool !{} =
    let mean <- response_mean(events, [1.2, 0.7], [0.2, 0.9], [0.2, 0.55, 1.05, 1.45])
    let first <- near(mean[0], expected[0])
    let second <- near(mean[1], expected[1])
    let third <- near(mean[2], expected[2])
    let fourth <- near(mean[3], expected[3])
    return first && second && third && fourth

test "the planted weights give the stated early and late means" [numbers=float64] =
    expect planted_mean([1.0, 0.0, 1.0], [0.0, 1.56, 0.78, 0.63])
    expect planted_mean([0.0, 1.0, 1.0], [0.0, 0.0, 1.14, 1.71])
    expect not planted_mean([0.0, 1.0, 1.0], [0.0, 1.56, 0.78, 0.63])

object Bracketings : Real 8

program bracketings(sentence : String[Fin Word], preference : Real[Fin Path]) : Word -> Bracketings
    let proofs = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let found <- alternatives(proofs)
    case found
        D.Ok(readings) =>
            let early = readings.early
            let late = readings.late
            let probabilities = readings.probabilities
            return [early[0], early[1], early[2], late[0], late[1], late[2], probabilities[0], probabilities[1]]
        D.Err(problem) =>
            perform reject.abort[Real[Fin 8]](problem)

test "each proof is assigned to its bracketing with the rule probability" [numbers=float64] =
    expect bracketings(["we", "saw", "them"], [0.25, 0.75]) == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.25, 0.75] within 1e-12
    expect bracketings(["we", "saw", "them"], [0.6, 0.4]) == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.6, 0.4] within 1e-12

define reading_of(kind : Bracketing, mark : Real) : Reading !{} =
    return {bracketing = kind, events = [mark, 0.0, 1.0], probability = mark}

define refused(found : D.List[Reading], expected : Problem) : Bool !{} =
    let result <- collect(found)
    case result
        D.Err(problem) =>
            return problem == expected
        D.Ok(_) =>
            return false

define collected(found : D.List[Reading]) : Bool !{} =
    let result <- collect(found)
    case result
        D.Ok(readings) =>
            let probabilities = readings.probabilities
            return readings.early[0] == 0.25 && readings.late[0] == 0.75 && probabilities[0] == 0.25 && probabilities[1] == 0.75
        D.Err(_) =>
            return false

define collection_cases() : Bool !{} =
    let early <- reading_of(EarlyAttachment, 0.25)
    let late <- reading_of(LateAttachment, 0.75)
    let unattached <- reading_of(Unattached, 0.5)
    let double <- reading_of(DoubleAttachment, 0.5)
    let either_order <- collected(D.Cons(late, D.Cons(early, D.Nil)))
    let in_order <- collected(D.Cons(early, D.Cons(late, D.Nil)))
    let no_proofs <- refused(D.Nil, MissingBracketing)
    let no_late <- refused(D.Cons(early, D.Nil), MissingBracketing)
    let no_early <- refused(D.Cons(late, D.Nil), MissingBracketing)
    let two_early <- refused(D.Cons(early, D.Cons(late, D.Cons(early, D.Nil))), RepeatedBracketing)
    let two_late <- refused(D.Cons(late, D.Cons(early, D.Cons(late, D.Nil))), RepeatedBracketing)
    let no_attachment <- refused(D.Cons(early, D.Cons(unattached, D.Cons(late, D.Nil))), UnclassifiedProof)
    let two_attachments <- refused(D.Cons(double, D.Nil), UnclassifiedProof)
    return either_order && in_order && no_proofs && no_late && no_early && two_early && two_late && no_attachment && two_attachments

test "collecting readings needs exactly one proof of each bracketing" =
    expect collection_cases()

object Definedness : Real 3

# Whether the probability of the early parse and one late mean are finite, and
# the probability itself where it is, -1 where it is not.
define definedness(law : ResponseLaw) : Real[Fin 3] !{} =
    let probability = law.probabilities[0]
    let means = law.means
    let probability_finite <- Math.finite(probability)
    let mean_finite <- Math.finite(means[1, 2])
    return [select(probability_finite, 1.0, 0.0), select(mean_finite, 1.0, 0.0), select(probability_finite, probability, -1.0)]

# The structural listing is read at `structural`, which the programs fix at
# the uniform preference; the tests also pass a vertex there.
program law_definedness(
    sentence : String[Fin Word], structural : Real[Fin Path], preference : Real[Fin Path],
) : Word -> Definedness
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", structural))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let summary <- definedness(law)
    return summary

test "the proofs of a grammatical sentence give a defined law" [numbers=float64] =
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.25, 0.75]) == [1.0, 1.0, 0.25] within 1e-12
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.999, 0.001]) == [1.0, 1.0, 0.999] within 1e-12

test "the law is defined at both vertices of the simplex" [numbers=float64] =
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [1.0, 0.0]) == [1.0, 1.0, 1.0] within 1e-12
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.0, 1.0]) == [1.0, 1.0, 0.0] within 1e-12

handler outcome[A : Type] for Abort[Problem] : A -> D.Result[Problem, A] [coverage=total, forwards=none, implementation=authored]
    return x =>
        return D.Ok(x)
    abort[B : Type](problem : Problem) resumes 0 =>
        return D.Err(problem)

define inspect_structure(structural : Real[Fin Path]) : D.Result[Problem, Real[Fin 3]] !{} =
    handle reject with outcome[Real[Fin 3]] in
        law_definedness(["we", "saw", "them"], structural, [0.25, 0.75])

define missing_bracketing(structural : Real[Fin Path]) : Bool !{} =
    let found <- inspect_structure(structural)
    case found
        D.Err(MissingBracketing) =>
            return true
        _ =>
            return false

test "a structural listing at either vertex lacks one bracketing" [numbers=float64] =
    expect missing_bracketing([1.0, 0.0])
    expect missing_bracketing([0.0, 1.0])
    expect not missing_bracketing([0.5, 0.5])

object Listing : Real 3

# Count the listed proofs and sum their masses by bracketing.
define listing_summary(found : D.List[Reading]) : Real[Fin 3] !{reject} =
    let count <- D.fold_left[Reading, Real](tally, 0.0, found)
    let masses <- bracketing_mass(found)
    case masses
        D.Ok(probabilities) =>
            return [count, probabilities[0], probabilities[1]]
        D.Err(problem) =>
            perform reject.abort[Real[Fin 3]](problem)
where
    define tally(sofar : Real, reading : Reading) : Real !{} =
        return sofar + 1.0

program listing(sentence : String[Fin Word], preference : Real[Fin Path]) : Word -> Listing
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let found <- readings(weighted)
    let summary <- listing_summary(found)
    return summary

test "at a vertex the parser lists only the proof of positive weight" [numbers=float64] =
    expect listing(["we", "saw", "them"], [0.25, 0.75]) == [2.0, 0.25, 0.75] within 1e-12
    expect listing(["we", "saw", "them"], [1.0, 0.0]) == [1.0, 1.0, 0.0] within 1e-12
    expect listing(["we", "saw", "them"], [0.0, 1.0]) == [1.0, 0.0, 1.0] within 1e-12

define mass_cases() : Bool !{} =
    let early <- reading_of(EarlyAttachment, 0.25)
    let late <- reading_of(LateAttachment, 0.75)
    let double <- reading_of(DoubleAttachment, 0.5)
    let both <- inspect_listing(D.Cons(late, D.Cons(early, D.Nil)))
    let only_early <- inspect_listing(D.Cons(early, D.Nil))
    let none <- inspect_listing(D.Nil)
    let repeated <- inspect_listing(D.Cons(early, D.Cons(early, D.Nil)))
    let unclassified <- inspect_listing(D.Cons(early, D.Cons(double, D.Nil)))
    let first <- same_listing(both, [2.0, 0.25, 0.75])
    let second <- same_listing(only_early, [1.0, 0.25, 0.0])
    let third <- same_listing(none, [0.0, 0.0, 0.0])
    let fourth <- same_listing(repeated, [2.0, 0.5, 0.0])
    case unclassified
        D.Err(UnclassifiedProof) =>
            return first && second && third && fourth
        _ =>
            return false
where
    define inspect_listing(found : D.List[Reading]) : D.Result[Problem, Real[Fin 3]] !{} =
        handle reject with outcome[Real[Fin 3]] in
            listing_summary(found)
    define same_listing(found : D.Result[Problem, Real[Fin 3]], expected : Real[Fin 3]) : Bool !{} =
        case found
            D.Err(_) =>
                return false
            D.Ok(observed) =>
                return observed[0] == expected[0] && observed[1] == expected[1] && observed[2] == expected[2]

test "a bracketing's mass sums its listed proofs and is zero when none is listed" =
    expect mass_cases()

object Law : Real 10

define law_summary(law : ResponseLaw) : Real[Fin 10] !{} =
    let p = law.probabilities
    let m = law.means
    return [p[0], p[1], m[0, 0], m[0, 1], m[0, 2], m[0, 3], m[1, 0], m[1, 1], m[1, 2], m[1, 3]]

# The preference that the driver forms from a log odds, as the logistic
# function of it and of its negation.
program logistic_law(sentence : String[Fin Word], log_odds : Real) : Word -> Law
    let preference = [sigmoid(log_odds), sigmoid(0.0 - log_odds)]
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let summary <- law_summary(law)
    return summary

# In float64 the logistic function of 800 is 1 and that of -800 is 0, so a
# fitted log odds of that size reaches a vertex of the simplex.
test "a log odds whose logistic value reaches a vertex gives the law of one bracketing" [numbers=float64] =
    expect logistic_law(["we", "saw", "them"], 0.0) == [0.5, 0.5, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12
    expect logistic_law(["we", "saw", "them"], 800.0) == [1.0, 0.0, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12
    expect logistic_law(["we", "saw", "them"], -800.0) == [0.0, 1.0, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12

object Window : Real 2

program vertex_density(sentence : String[Fin Word], preference : Real[Fin Path], window : Real[Fin Tick]) : Word -> Window
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let means = law.means
    let probabilities = law.probabilities
    marginalize path : Path <- Categorical(probs=probabilities)
        let center = means[path]
        observe window <- MultivariateNormal(loc=center, scale_tril=[[0.08, 0.0, 0.0, 0.0], [0.0, 0.08, 0.0, 0.0], [0.0, 0.0, 0.08, 0.0], [0.0, 0.0, 0.0, 0.08]])
    return probabilities

define window_weight(preference : Real[Fin Path], window : Real[Fin Tick]) : Real[Fin Path] * LogWeight !{reject} =
    handle score with W.weigh in
        vertex_density(["we", "saw", "them"], preference, window)

define window_log_density(preference : Real[Fin Path], window : Real[Fin Tick]) : Real !{reject} =
    let weighed <- window_weight(preference, window)
    let (_, log_mass) = weighed
    return weight_value(log_mass)

# At a vertex the mixture (9) has one component, so a window equal to that
# bracketing's mean has the density of a four-dimensional normal at its
# center, -4 log(0.08 sqrt(2 pi)), and a window equal to the other mean has
# that density times exp(-d / (2 0.08^2)), d the squared distance of the means.
define vertex_log_densities() : Bool !{reject} =
    let center = 0.0 - 4.0 * log(0.08 * sqrt(2.0 * 3.141592653589793))
    let early_at_early <- window_log_density([1.0, 0.0], [0.0, 1.56, 0.78, 0.63])
    let late_at_late <- window_log_density([0.0, 1.0], [0.0, 0.0, 1.14, 1.71])
    let late_at_early <- window_log_density([0.0, 1.0], [0.0, 1.56, 0.78, 0.63])
    let distance = 1.56 * 1.56 + 0.36 * 0.36 + 1.08 * 1.08
    let off = center - distance / (2.0 * 0.08 * 0.08)
    return abs(early_at_early - center) < 1e-9 && abs(late_at_late - center) < 1e-9 && abs(late_at_early - off) < 1e-6

define check_vertices() : D.Result[Problem, Bool] !{} =
    handle reject with outcome[Bool] in
        vertex_log_densities()

define densities_agree() : Bool !{} =
    let checked <- check_vertices()
    case checked
        D.Ok(agrees) =>
            return agrees
        D.Err(_) =>
            return false

test "the mixture at a vertex is the density of its one bracketing" [numbers=float64] =
    expect densities_agree()

test "a completion keeps the attachment of its premises and a second attachment is refused" =
    expect carry(Unattached, EarlyAttachment) == EarlyAttachment
    expect carry(LateAttachment, Unattached) == LateAttachment
    expect carry(EarlyAttachment, LateAttachment) == DoubleAttachment
    expect attach_early(Unattached, Unattached) == EarlyAttachment
    expect attach_late(Unattached, LateAttachment) == DoubleAttachment
```
