# Modeling responses to a recognized prefix

A parser report becomes a prediction about a recording in three steps: the report is placed at a time on the recording's clock, its value is spread over the samples that follow according to a lag kernel, and the resulting mean enters a likelihood suited to the kind of response. The recording examples take these steps at the scale of a corpus, where it is hard to see what any one of them contributes. This module takes them for a single report from a two-word input, so that every intermediate value can be checked by hand.

The report is the one that [`proof_ports.mg`](mg.qvr.md) produces at *Jo* in *sees Jo*, where the recognizer first accepts the prefix. We give it a weight, place it at the onset of *Jo* with [`timecourse.alignment`](../../../packages/timecourse/timecourse/alignment.qvr.md), convolve it with a fast kernel and with a hemodynamic kernel from [`response_models.encoding`](../../../packages/response_models/response_models/encoding.qvr.md), and score a reading time, a fixation, and an electrode sample with [`response_models.likelihood`](../../../packages/response_models/response_models/likelihood.qvr.md).

## From an accepted prefix to an event

Let $r_t = (o_t, t, v_t)$ be the report at cut $t$, with occurrence $o_t$, availability index $t$, and verdict $v_t$. `accepted` keeps the reports whose verdict is $\mathrm{Parsed}$ and replaces the verdict with a weight $\beta$, giving the marks

$$
K = \lbrace (o_t, t, \beta) : v_t = \mathrm{Parsed}(d) \text{ for some } d \rbrace. \tag{1}
$$

An *anchor* $(o, \tau, q)$ assigns an occurrence $o$ a time $\tau$ on the recording clock and a share $q \in [0, 1]$. [`place`](../../../packages/timecourse/timecourse/alignment.qvr.md) emits one event for each anchor of each mark and requires the shares of a mark's anchors to sum to one, and `amplitudes` multiplies the value by the share. The mark $(o, t, \beta)$ with anchors $(o, \tau_1, q_1), \ldots, (o, \tau_n, q_n)$ thus contributes the events

$$
(\tau_i, t, q_i \beta), \qquad i = 1, \ldots, n, \qquad \sum_{i=1}^{n} q_i = 1, \tag{2}
$$

each of which keeps the availability index of its report. In the fixture, the only accepted report is $(\text{object}, 2, \beta)$, and its one anchor places it at $\tau = 1$ second on the trial clock with share 1.

```qvr
import mg.chains as G
import mg.derivations as T
import mg.recognizer as MG
import parser_observers.runs as P
import proof_ports.mg as Port
import response_models as R
import response_models.encoding as E
import response_models.likelihood as L
import state_measures as S
import std.data as D
import timecourse as TC
import timecourse.alignment as A

define accepted(
    reports : D.List[P.Report[MG.Recognition](S.Prefix)], weight : Real,
) : D.List[TC.Mark[Real]] !{} =
    case reports
        D.Nil =>
            return D.Nil
        D.Cons(P.PrefixReport(report), rest) =>
            let remaining <- accepted(rest, weight)
            case report.value
                MG.Parsed(_) =>
                    return D.Cons({occurrence = report.occurrence, available = report.available, value = weight}, remaining)
                _ =>
                    return remaining

define drivers(weight : Real, clock : TC.Clock) : D.Result[TC.Problem, TC.Stream[A.Allocated[Real], TC.Point]] !{} =
    let rules <- G.standard()
    let verb = T.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Cat("v", G.End)))
    let noun = T.Item("Jo", G.Cat("d", G.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let input = D.Cons({occurrence = "verb", value = "sees"}, D.Cons({occurrence = "object", value = "Jo"}, D.Nil))
    let reports <- Port.recognize_prefixes({rules = rules, lexicon = lexicon, start = "v"}, input)
    let marks <- accepted(reports, weight)
    let anchors : D.List[A.Anchor] = D.Cons({occurrence = "object", time = 1.0, share = 1.0}, D.Nil)
    A.place[Real](clock, marks, anchors)
```

## Predicted responses and their likelihoods

Before any kernel is applied, [`through`](../../../packages/timecourse/timecourse.qvr.md) restricts the stream to the events whose availability index is at most a stated cut, here 2. For events $(\tau_e, t_e, a_e)$ and a kernel $k$, [`points`](../../../packages/response_models/response_models/encoding.qvr.md) then evaluates the [convolution](https://en.wikipedia.org/wiki/Convolution) of the event train with $k$ at each acquisition time $u_j$:

$$
\nu_j = \sum_{e : t_e \leq 2} a_e k(u_j - \tau_e). \tag{3}
$$

The tests use two kernels. The fast kernel is the unit-height triangle with peak $p = 0.25$ and end $c = 1$ seconds,

$$
k_\triangle(\lambda) = \max\Bigl(0, \min\Bigl(\frac{\lambda}{p}, \frac{c - \lambda}{c - p}\Bigr)\Bigr), \tag{4}
$$

and the slow kernel `double_gamma` is a difference of two gamma densities with shapes 6 and 16 and unit scale, with the second weighted by $1/6$:

$$
k_\gamma(\lambda) = \frac{\lambda^{5} e^{-\lambda}}{5!} - \frac{1}{6} \cdot \frac{\lambda^{15} e^{-\lambda}}{15!} \quad \text{for } \lambda > 0, \qquad k_\gamma(\lambda) = 0 \quad \text{for } \lambda \leq 0. \tag{5}
$$

Both kernels are zero at nonpositive lags, so no sample before an event responds to it. With $\beta = 2$ and the event at $\tau = 1$, (3) and (4) give $\nu = 2 k_\triangle(-0.5) = 0$ at $u = 0.5$ and $\nu = 2 k_\triangle(0.25) = 2$ at $u = 1.25$. Under (5), the response at $u = 0.5$ is again zero and the response at $u = 6$ is $2 k_\gamma(5) > 0$.

The value $\nu = 2$ at $u = 1.25$ then serves as the predictor in three likelihoods. We write $\varphi(x; m, s)$ for the normal density with mean $m$ and standard deviation $s$.

First, a reading time of $y = 2$ seconds is scored under a log-normal distribution with log-mean $0.1 \nu$ and log-standard deviation $0.4$:

$$
\log p(y) = \log \varphi(\log y; 0.1 \nu, 0.4) - \log y. \tag{6}
$$

Second, a fixation that selects target 1 of two targets with logits $(0, \nu)$, and whose duration is missing, is scored by the log of a softmax probability, to which a missing duration adds nothing:

$$
\log p(\text{target } 1) = \nu - \log\bigl(e^{0} + e^{\nu}\bigr). \tag{7}
$$

Third, an electrode sample $y = 2.1$ is scored as one independent Gaussian observation with mean $\nu$ and standard deviation $0.3$, that is, $\log \varphi(2.1; \nu, 0.3)$.

The test also maps two source amplitudes to two sensors with the linear observation operator [`project`](../../../packages/response_models/response_models/encoding.qvr.md), $y = W x$. With $W$ having rows $(1, 0.5)$ and $(0, 1)$ and $x = (\nu, \nu / 2)$, the first sensor reads $1.25 \nu$, which exceeds the first source alone because the second source also projects to it.

## Tests

The first test runs the entire chain and checks the four values of (3) derived above, that each of the three likelihoods is defined, and that the first sensor exceeds its first source. The second test evaluates the three likelihoods at $\nu = 2$ and compares each with the closed form in (6), (7), and the Gaussian density.

```qvr
define modality_checks() : Bool !{} =
    let clock : TC.Clock = {run = "trial", name = "elapsed", unit = "s"}
    let aligned <- drivers(2.0, clock)
    let kernel <- E.triangle(0.25, 1.0)
    case (aligned, kernel)
        (D.Ok(allocated), D.Ok(response)) =>
            let source <- A.amplitudes(allocated)
            let observable <- TC.through[Real, TC.Point](source, 2)
            let fast <- E.points[2](observable, clock, [0.5, 1.25], response)
            let bold <- E.points[2](observable, clock, [0.5, 6.0], E.double_gamma)
            compare_modalities(fast, bold)
        _ =>
            return false

define compare_modalities(
    fast : D.Result[R.Problem, Real[Fin 2]], bold : D.Result[R.Problem, Real[Fin 2]],
) : Bool !{} =
    case (fast, bold)
        (D.Ok(neural), D.Ok(hemodynamic)) =>
            let reading <- L.lognormal(L.Time(2.0), neural[1] * 0.1, 0.4)
            let gaze <- L.fixation(D.Cons(0.0, D.Cons(neural[1], D.Nil)), 1, L.Missing, 0.0, 0.4)
            let signal : D.List[L.GaussianRow] = D.Cons({mean = neural[1], value = D.Some(2.1)}, D.Nil)
            let electrodes <- L.gaussian_iid(signal, 0.3)
            let sensors <- E.project[2, 2]([[1.0, 0.5], [0.0, 1.0]], [neural[1], neural[1] / 2.0])
            let scores = (reading, gaze, electrodes)
            case scores
                (D.Ok(_), D.Ok(_), D.Ok(_)) =>
                    return neural[0] == 0.0 && neural[1] == 2.0 && hemodynamic[0] == 0.0 && hemodynamic[1] > 0.0 && sensors[0] > neural[1]
                _ =>
                    return false
        _ =>
            return false

test "one MG report drives duration, gaze, sensor and BOLD predictions" [numbers=float64] =
    expect modality_checks()

define closed_forms() : Bool !{} =
    let reading <- L.lognormal(L.Time(2.0), 0.2, 0.4)
    let gaze <- L.fixation(D.Cons(0.0, D.Cons(2.0, D.Nil)), 1, L.Missing, 0.0, 0.4)
    let signal : D.List[L.GaussianRow] = D.Cons({mean = 2.0, value = D.Some(2.1)}, D.Nil)
    let electrodes <- L.gaussian_iid(signal, 0.3)
    case (reading, gaze, electrodes)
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

One report thus yields predictions for a duration, a discrete choice, a fast sampled signal, and a slow one. All four share the marks, the anchors, and the availability cut. The duration, the choice, and the fast signal also share the triangular kernel and differ only in the likelihood that scores them; the slow prediction uses the double-gamma kernel at its own acquisition times and is not scored by a likelihood here. For the same chain applied to recorded reading times, eye movements, EEG, MEG, and fMRI, see the [recording examples](../../recordings/README.md); for the observation models that replace the bare projection and the hemodynamic kernel there, see [`response_models.electromagnetic`](../../../packages/response_models/response_models/electromagnetic.qvr.md) and [`response_models.hemodynamics`](../../../packages/response_models/response_models/hemodynamics.qvr.md).
