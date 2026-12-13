# Using one MG report in several response models

The recognizer accepts the second prefix of *sees Jo*. We weight that report, anchor it to the presentation of *Jo*, and use the resulting event in duration, fixation, sensor, and BOLD predictions. The two neural encodings use different response kernels and acquisition times.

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
```
