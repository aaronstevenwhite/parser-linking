---
title: "Modeling responses to a recognized prefix"
description: "Carry one accepted prefix report through alignment and convolution to reading-time, fixation, electrode and BOLD predictions, each checkable by hand."
---

One report of a parser becomes a prediction about a recording in three steps: the report is placed at a time on the recording's clock, its value is spread over the samples that follow according to a lag kernel, and the resulting mean enters a likelihood suited to the kind of response. The recording examples take these steps at the scale of a corpus, where it is hard to see what any one of them contributes. This module takes them for a single report from a two-word input, so that every intermediate value can be checked by hand.

The report is the one that [`proof_ports.mg`](mg.qvr.md) produces at *Jo* in *sees Jo*, where the recognizer first accepts the prefix. The module gives it a weight, places it at the onset of *Jo* with [`timecourse.alignment`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/src/timecourse/alignment.qvr.md), and convolves the resulting event train with a fast kernel and with the hemodynamic kernel of [`fmri.response`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri/response.qvr.md). It then scores a reading time, a fixation, and an electrode sample. The weight, the kernels and the observed values are chosen for ease of calculation, and the resulting numbers illustrate the computation only.

## From an accepted prefix to an event

Let $r_t = (o_t, t, v_t)$ be the report at cut $t$, with occurrence $o_t$, availability index $t$, and verdict $v_t$. `accepted` keeps the reports whose verdict is $\mathrm{Parsed}$ and replaces the verdict with a weight $\beta$, giving the marks

$$
K = \lbrace (o_t, t, \beta) : v_t = \mathrm{Parsed}(d) \text{ for some } d \rbrace. \tag{1}
$$

An *anchor* $(o, \tau, q)$ assigns an occurrence $o$ a time $\tau$ on the recording clock and a share $q \in [0, 1]$. [`place`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/src/timecourse/alignment.qvr.md) emits one event for each anchor of each mark and requires the shares of a mark's anchors to sum to one, and `amplitudes` multiplies the value by the share. The mark $(o, t, \beta)$ with anchors $(o, \tau_1, q_1), \ldots, (o, \tau_n, q_n)$ thus contributes the events

$$
(\tau_i, t, q_i \beta), \qquad i = 1, \ldots, n, \qquad \sum_{i=1}^{n} q_i = 1, \tag{2}
$$

each of which keeps the availability index of its report. In the fixture, the only accepted report is $(\text{object}, 2, \beta)$, and its one anchor places it at $\tau = 1$ second on the trial clock with share 1.

The following definitions build the fixture. `accepted` computes (1) when every verdict is an acceptance or a rejection. When the recognizer does not support a prefix, stops its search at a bound, or produces a certificate that fails its check, `accepted` refuses the entire list with a `Problem` that holds the occurrence of that prefix, since such a verdict neither accepts nor rejects.

`drivers` runs the recognizer on *sees Jo*, converts the reports to marks and places them. It returns a refusal of `accepted` unchanged, and it returns the `Problem` of `place` as `Unplaced` in `D.Err` when the anchors do not satisfy the constraint in (2). `canonical_double_gamma` evaluates the one component of `GammaDifference` in `fmri.response` at the parameters of the hemodynamic kernel that (5) below states.

```qvr
import mg.chains as G
import mg.derivations as T
import mg.recognizer as MG
import parser_observers.runs as P
import proof_ports.mg as Port
import chronometry as C
import chronometry.events as L
import clocks as Clock
import convolution as K
import convolution.encode as E
import electrophysiology.forward as F
import fmri.response as H
import observation.series as O
import reading.sequences as FixationScores
import state_measures as S
import std.data as D
import timecourse as TC
import timecourse.alignment as A

define canonical_double_gamma(lag : Real) : Real !{} =
    let parameters : H.GammaDifference.Parameters = {peak_delay = 6.0, undershoot_delay = 16.0, peak_dispersion = 1.0, undershoot_dispersion = 1.0, ratio = 6.0, onset = 0.0}
    let response <- H.GammaDifference.values(parameters, lag)
    return sum(response)

family TrialClock : Type
    constructor TrialClock : TrialClock

family Evidence : Type
    constructor Evidence : Evidence

# A parsed prefix becomes a mark and a rejected prefix gives none. A prefix
# the recognizer does not support, a search stopped by its bounds, and an
# invalid certificate each refuse the whole list by the prefix's occurrence,
# since none of them is an acceptance or a rejection.
family Problem : Type
    constructor UnsupportedPrefix : String -> Problem
    constructor UndecidedPrefix : String, String -> Problem
    constructor InvalidPrefix : String, String -> Problem
    constructor Unplaced : TC.Problem -> Problem

define accepted(
    reports : D.List[P.Report[MG.Recognition](S.Prefix)], weight : Real,
) : D.Result[Problem, D.List[TC.Mark[Real, Evidence]]] !{} =
    let none : D.List[TC.Mark[Real, Evidence]] = D.Nil
    let gathered <- D.fold_left[P.Report[MG.Recognition](S.Prefix), D.Result[Problem, D.List[TC.Mark[Real, Evidence]]]](add, D.Ok(none), reports)
    case gathered
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(reversed) =>
            let marks <- D.reverse[TC.Mark[Real, Evidence]](reversed)
            return D.Ok(marks)
where
    define add(
        sofar : D.Result[Problem, D.List[TC.Mark[Real, Evidence]]], entry : P.Report[MG.Recognition](S.Prefix),
    ) : D.Result[Problem, D.List[TC.Mark[Real, Evidence]]] !{} =
        let P.PrefixReport(report) = entry
        case sofar
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(marks) =>
                case report.value
                    MG.Parsed(_) =>
                        let mark : TC.Mark[Real, Evidence] = {occurrence = report.occurrence, available = Clock.Tick[Evidence](report.available), value = weight}
                        return D.Ok(D.Cons(mark, marks))
                    MG.Rejected =>
                        return D.Ok(marks)
                    MG.Unsupported =>
                        return D.Err(UnsupportedPrefix(report.occurrence))
                    MG.Incomplete(reason) =>
                        return D.Err(UndecidedPrefix(report.occurrence, reason))
                    MG.Invalid(reason) =>
                        return D.Err(InvalidPrefix(report.occurrence, reason))

define drivers(weight : Real, clock : Clock.Clock[TrialClock](Clock.Metric)) : D.Result[Problem, TC.Stream[TC.Mark[A.Allocated[Real], Evidence], TrialClock, TC.Point]] !{} =
    let rules : G.Rules = {order = G.Structural, locality = G.UniqueAtMove, specifiers = G.Transparent, heads = false, covert = false, rightward = false}
    let verb = T.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Cat("v", G.End)))
    let noun = T.Item("Jo", G.Cat("d", G.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let input = D.Cons({occurrence = "verb", value = "sees"}, D.Cons({occurrence = "object", value = "Jo"}, D.Nil))
    let reports <- Port.recognize_prefixes({rules = rules, lexicon = lexicon, start = "v"}, input)
    let found <- accepted(reports, weight)
    case found
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(marks) =>
            let anchors : D.List[A.Anchor] = D.Cons({occurrence = "object", time = 1.0, share = 1.0}, D.Nil)
            let placed <- A.place[Real, Evidence, TrialClock](clock, marks, anchors)
            case placed
                D.Err(problem) =>
                    return D.Err(Unplaced(problem))
                D.Ok(stream) =>
                    return D.Ok(stream)
```

## Predicted responses and their likelihoods

Before any kernel is applied, [`through`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/src/timecourse.qvr.md) restricts the stream to the events whose availability index is at most a stated cut, here 2. For events $(\tau_e, t_e, a_e)$ and a kernel $k$, [`sample_points`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/convolution/src/convolution/encode.qvr.md) then evaluates the [convolution](https://en.wikipedia.org/wiki/Convolution) of the event train with $k$ at each acquisition time $u_j$:

$$
\nu_j = \sum_{e : t_e \leq 2} a_e k(u_j - \tau_e). \tag{3}
$$

The tests use two kernels. The fast kernel is the unit-height triangle with peak $p = 0.25$ and end $c = 1$ seconds,

$$
k_\triangle(\lambda) = \max\Bigl(0, \min\Bigl(\frac{\lambda}{p}, \frac{c - \lambda}{c - p}\Bigr)\Bigr), \tag{4}
$$

and the slow kernel `canonical_double_gamma` is a difference of two gamma densities with shapes 6 and 16 and unit scale, with the second weighted by $1/6$:

$$
k_\gamma(\lambda) = \frac{\lambda^{5} e^{-\lambda}}{5!} - \frac{1}{6} \cdot \frac{\lambda^{15} e^{-\lambda}}{15!} \quad \text{for } \lambda > 0, \qquad k_\gamma(\lambda) = 0 \quad \text{for } \lambda \leq 0. \tag{5}
$$

Both kernels are zero at nonpositive lags, so no sample before an event responds to it. With $\beta = 2$ and the event at $\tau = 1$, (3) and (4) give $\nu = 2 k_\triangle(-0.5) = 0$ at $u = 0.5$ and $\nu = 2 k_\triangle(0.25) = 2$ at $u = 1.25$. Under (5), the response at $u = 0.5$ is again zero and the response at $u = 6$ is $2 k_\gamma(5) > 0$.

The value $\nu = 2$ at $u = 1.25$ is then the predictor in three likelihoods. Let $\varphi(x; m, s)$ be the normal density with mean $m$ and standard deviation $s$.

First, a reading time of $y = 2$ seconds is scored under a log-normal distribution with log-mean $0.1 \nu$ and log-standard deviation $0.4$:

$$
\log p(y) = \log \varphi(\log y; 0.1 \nu, 0.4) - \log y. \tag{6}
$$

Second, a fixation that selects target 1 of two targets with logits $(0, \nu)$, and whose duration is missing, is scored by the log of a softmax probability, to which a missing duration adds nothing:

$$
\log p(\text{target } 1) = \nu - \log\bigl(e^{0} + e^{\nu}\bigr). \tag{7}
$$

Third, an electrode sample $y = 2.1$ is scored as one independent Gaussian observation with mean $\nu$ and standard deviation $0.3$, that is, $\log \varphi(2.1; \nu, 0.3)$.

The test also maps two source amplitudes to two sensors with the linear observation operator [`raw_project`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/electrophysiology/src/electrophysiology/forward.qvr.md), $y = W x$. `raw_project` takes the field with one row per source, and so the argument in the test is the transpose of $W$. With $W$ having rows $(1, 0.5)$ and $(0, 1)$ and $x = (\nu, \nu / 2)$, the first sensor reads $1.25 \nu$, which exceeds the first source alone because the second source also projects to it.

## Tests

The block below declares five tests. The first runs the entire chain. It checks the two values of (3) under the triangular kernel exactly, checks under the double-gamma kernel that the response is zero at $u = 0.5$ and that it equals the $2 k_\gamma(5) \approx 0.350882$ of (5) at $u = 6$ to within $10^{-12}$, and requires that each of the three likelihoods be defined. It also requires the first sensor to read exactly $1.25 \nu = 2.5$.

The same test requires `GammaDifference` to have one component and `canonical_double_gamma` to agree with (5) to within $10^{-12}$ at nine lags, namely $-1$, $0$, $1$, $3$, $4.9985$, $8$, $12$, $15.75$, and $25$. These lie before the event, at it, on both sides of the maximum of (5) near $4.9985$, and through the undershoot, whose minimum is near $15.75$.

The second test applies `accepted` to the recognizer's reports on two inputs. No prefix of *sees different* parses, and the test requires the empty list of marks. For *sees Jo*, it requires exactly one mark, with the occurrence `object`, the availability index 2 and the value $\beta = 2$.

The third and fourth tests check the refusals of `accepted`. The third gives the recognizer an input whose second token is empty, which it does not support, and requires `UnsupportedPrefix` with the occurrence `object`. The fourth passes `accepted` two hand-built reports, one whose verdict reports a search stopped at a bound and one whose verdict reports an invalid certificate, and requires `UndecidedPrefix` and `InvalidPrefix`, each with the occurrence `object` and the reason that the report gives.

The fifth test evaluates the three likelihoods at $\nu = 2$ and compares each with its closed form, (6), (7), and the Gaussian log-density, to within $10^{-12}$ in double precision.

```qvr
define fast_response(lag : Real) : Real !{} =
    K.triangle_value(0.25, 1.0, lag)

define amplitude(mark : TC.Mark[Real, Evidence]) : Real !{} =
    return mark.value

define modality_checks() : Bool !{} =
    let run : Clock.Run = {session = "study", run = "trial"}
    let clock = Clock.MetricClock(TrialClock, run, "elapsed", 1.0)
    let aligned <- drivers(2.0, clock)
    case aligned
        D.Ok(allocated) =>
            let source <- A.amplitudes[Evidence, TrialClock](allocated)
            let observable <- TC.through[Real, Evidence, TrialClock, TC.Point](source, Clock.Tick[Evidence](2))
            let values <- TC.map_payload[TC.Mark[Real, Evidence], Real, TrialClock, TC.Point](amplitude, observable)
            let entries <- TC.entries_of(values)
            let fast <- E.sample_points[2](entries, [0.5, 1.25], fast_response)
            let bold <- E.sample_points[2](entries, [0.5, 6.0], canonical_double_gamma)
            compare_modalities(fast, bold)
        D.Err(_) =>
            return false

define compare_modalities(neural : Real[Fin 2], hemodynamic : Real[Fin 2]) : Bool !{} =
    let duration_score <- L.lognormal(C.Time(2.0), neural[1] * 0.1, 0.4)
    let gaze <- FixationScores.lognormal_fixation[2]([0.0, neural[1]], 1, C.Missing, 0.0, 0.4)
    let electrodes <- O.gaussian_iid[1]([2.1], [neural[1]], [true], 0.3)
    let sensors <- F.raw_project[1, 2, 2]([[neural[1], neural[1] / 2.0]], [[1.0, 0.0], [0.5, 1.0]])
    let peak = exp(5.0 * log(5.0) - 5.0) / 120.0
    let undershoot = exp(15.0 * log(5.0) - 5.0) / (6.0 * 1307674368000.0)
    let expected_bold = 2.0 * (peak - undershoot)
    case (duration_score, gaze, electrodes)
        (D.Ok(_), D.Ok(_), D.Ok(_)) =>
            return neural[0] == 0.0 && neural[1] == 2.0 && hemodynamic[0] == 0.0 && hemodynamic[1] > 0.0 && abs(hemodynamic[1] - expected_bold) < 1e-12 && sensors[0, 0] > neural[1] && sensors[0, 0] == 1.25 * neural[1]
        _ =>
            return false

# The closed form (5) of the double-gamma kernel.
define stated_double_gamma(lag : Real) : Real !{} =
    if lag > 0.0 then
        let peak = exp(5.0 * log(lag) - lag) / 120.0
        let undershoot = exp(15.0 * log(lag) - lag) / (6.0 * 1307674368000.0)
        return peak - undershoot
    else
        return 0.0

define kernel_agrees(lag : Real) : Bool !{} =
    let observed <- canonical_double_gamma(lag)
    let stated <- stated_double_gamma(lag)
    return abs(observed - stated) < 1e-12

# The kernel has one component and equals (5) before the event, at it, on both
# sides of the maximum near 4.9985, and through the undershoot, whose minimum is
# near 15.75.
define kernel_checks() : Bool !{} =
    let components = length(for c : H.GammaDifference.Component. c)
    let before <- kernel_agrees(-1.0)
    let origin <- kernel_agrees(0.0)
    let rise <- kernel_agrees(1.0)
    let steep <- kernel_agrees(3.0)
    let peak <- kernel_agrees(4.9985)
    let fall <- kernel_agrees(8.0)
    let crossing <- kernel_agrees(12.0)
    let trough <- kernel_agrees(15.75)
    let late <- kernel_agrees(25.0)
    return components == 1 && before && origin && rise && steep && peak && fall && crossing && trough && late

test "one MG report drives duration, gaze, sensor and BOLD predictions" [numbers=float64] =
    expect modality_checks()
    expect kernel_checks()

define recognized(object : String) : D.Result[Problem, D.List[TC.Mark[Real, Evidence]]] !{} =
    let rules : G.Rules = {order = G.Structural, locality = G.UniqueAtMove, specifiers = G.Transparent, heads = false, covert = false, rightward = false}
    let verb = T.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Cat("v", G.End)))
    let noun = T.Item("Jo", G.Cat("d", G.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let input = D.Cons({occurrence = "verb", value = "sees"}, D.Cons({occurrence = "object", value = object}, D.Nil))
    let reports <- Port.recognize_prefixes({rules = rules, lexicon = lexicon, start = "v"}, input)
    accepted(reports, 2.0)

define marks_accepted_prefixes() : Bool !{} =
    let unparsed <- recognized("different")
    let parsed <- recognized("Jo")
    case (unparsed, parsed)
        (D.Ok(D.Nil), D.Ok(D.Cons(mark, D.Nil))) =>
            let available <- Clock.tick_index[Evidence](mark.available)
            return mark.occurrence == "object" && available == 2 && mark.value == 2.0
        _ =>
            return false

# The recognizer does not support an empty token, so the prefix that ends in
# one is refused by its occurrence and gives neither a mark nor no mark.
define refuses_unsupported_prefix() : Bool !{} =
    let unsupported <- recognized("")
    case unsupported
        D.Err(UnsupportedPrefix(occurrence)) =>
            return occurrence == "object"
        D.Err(UndecidedPrefix(_, _)) | D.Err(InvalidPrefix(_, _)) | D.Err(Unplaced(_)) =>
            return false
        D.Ok(_) =>
            return false

test "only an accepted prefix becomes a mark" =
    expect marks_accepted_prefixes()

test "a prefix the recognizer does not support is refused" =
    expect refuses_unsupported_prefix()

# A search stopped by its bounds and an invalid certificate are refused by the
# prefix's occurrence and the recognizer's reason; neither leaves a mark.
define refusal_of(value : MG.Recognition) : D.Result[Problem, D.List[TC.Mark[Real, Evidence]]] !{} =
    let report : P.Report[MG.Recognition](S.Prefix) = P.PrefixReport({occurrence = "object", available = 2, value = value})
    accepted(D.Cons(report, D.Nil), 2.0)

define refuses_undecided_and_invalid() : Bool !{} =
    let stopped <- refusal_of(MG.Incomplete("item bound"))
    let invalid <- refusal_of(MG.Invalid("no proof tree"))
    case (stopped, invalid)
        (D.Err(UndecidedPrefix(first, why)), D.Err(InvalidPrefix(second, because))) =>
            return first == "object" && why == "item bound" && second == "object" && because == "no proof tree"
        _ =>
            return false

test "a stopped search and an invalid certificate are refused by occurrence" =
    expect refuses_undecided_and_invalid()

define closed_forms() : Bool !{} =
    let duration_score <- L.lognormal(C.Time(2.0), 0.2, 0.4)
    let gaze <- FixationScores.lognormal_fixation[2]([0.0, 2.0], 1, C.Missing, 0.0, 0.4)
    let electrodes <- O.gaussian_iid[1]([2.1], [2.0], [true], 0.3)
    case (duration_score, gaze, electrodes)
        (D.Ok(duration), D.Ok(landing), D.Ok(sample)) =>
            let z = (log(2.0) - 0.2) / 0.4
            let expected_duration = -0.9189385332046727 - log(0.4) - 0.5 * z * z - log(2.0)
            let expected_landing = 2.0 - log(1.0 + exp(2.0))
            let w = (2.1 - 2.0) / 0.3
            let expected_sample = -0.9189385332046727 - log(0.3) - 0.5 * w * w
            return abs(duration - expected_duration) < 1e-12 && abs(landing - expected_landing) < 1e-12 && abs(sample - expected_sample) < 1e-12
        _ =>
            return false

test "the three likelihoods equal their closed forms" [numbers=float64] =
    expect closed_forms()
```

One report thus yields predictions for a duration, a discrete choice, a fast sampled signal, and a slow one. All four share the marks, the anchors, and the availability cut. The duration, the choice, and the fast signal share the triangular kernel and differ in their likelihoods, and the slow prediction evaluates the double-gamma kernel at its own acquisition times.

The [recording examples](../../../recordings/src/recordings.qvr.md) apply this chain to reading times, eye movements, EEG, MEG, and fMRI. In place of the projection and kernel used here, they use the sensor models of [`electrophysiology.forward`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/electrophysiology/src/electrophysiology/forward.qvr.md) and the vascular models of [`fmri.vascular`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri/vascular.qvr.md).
