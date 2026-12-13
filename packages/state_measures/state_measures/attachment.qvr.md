# Transporting an attachment preference

Suppose an analysis distinguishes two possible attachment sites. Renaming the sites in the analysis and then asking which site it prefers should give the same answer as reading the preference first and renaming its result. This is a constraint even on a categorical response with no numerical scale.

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

family Queue : Type
    constructor ACold : Queue
    constructor AWarm : Queue
    constructor BCold : Queue
    constructor BWarm : Queue

family Ref : Type deriving (Eq)
    constructor SiteA : Ref
    constructor SiteB : Ref

define rename_queue(q : Queue) : Queue !{} =
    case q
        ACold =>
            return BCold
        AWarm =>
            return BWarm
        BCold =>
            return ACold
        BWarm =>
            return AWarm

define rename_ref(r : Ref) : Ref !{} =
    case r
        SiteA =>
            return SiteB
        SiteB =>
            return SiteA

define first(q : Queue) : Ref !{} =
    case q
        ACold | AWarm =>
            return SiteA
        BCold | BWarm =>
            return SiteB

model CacheAgenda of Ranked
    Agenda = Queue
    Candidate = Ref
    rename_agenda = rename_queue
    rename_candidate = rename_ref
    first_candidate = first

model CachePreference = reduct CacheAgenda along ranking_preference
```

The following indexed family makes expressions over these operations into values. Its indices check the input and result of every substitution. An expression can return a pair of sites and can itself be the input to an interpreter. The finite model above checks that two syntactically distinct expressions return the same preference at every state in its carrier.

```qvr
index Sort = AState | ASite | Together(Sort, Sort)

family Arrow(src : Sort, dst : Sort) : Type
    constructor Identity[k : Sort] : Arrow(k, k)
    constructor ReadPreference : Arrow(AState, ASite)
    constructor RenameState : Arrow(AState, AState)
    constructor RenameSite : Arrow(ASite, ASite)
    constructor Then[i : Sort, j : Sort, k : Sort] : Arrow(i, j) * Arrow(j, k) -> Arrow(i, k)
    constructor Pair[i : Sort, j : Sort, k : Sort] : Arrow(i, j) * Arrow(i, k) -> Arrow(i, Together(j, k))

family Val(s : Sort) : Type
    constructor Q : Queue -> Val(AState)
    constructor R : Ref -> Val(ASite)
    constructor Both[j : Sort, k : Sort] : Val(j) * Val(k) -> Val(Together(j, k))

family Hom[a : Sort, b : Sort] : Type = Val(a) -> Val(b) !{}

define read_preference(input : Val(AState)) : Val(ASite) !{} =
    let Q(q) = input
    let r <- first(q)
    return R(r)

define change_state(input : Val(AState)) : Val(AState) !{} =
    let Q(q) = input
    let result <- rename_queue(q)
    return Q(result)

define change_site(input : Val(ASite)) : Val(ASite) !{} =
    let R(r) = input
    let result <- rename_ref(r)
    return R(result)

define evaluate[a : Sort, b : Sort](term : Arrow(a, b)) : Hom[a, b] !{} =
    case term motive (i : Sort, j : Sort) => Hom[i, j]
        Identity =>
            return x -> x
        ReadPreference =>
            return read_preference
        RenameState =>
            return change_state
        RenameSite =>
            return change_site
        Then[i, j, k](left, right) =>
            let f <- evaluate[i, j](left)
            let g <- evaluate[j, k](right)
            return x -> g(f(x))
        Pair[i, j, k](left, right) =>
            let f <- evaluate[i, j](left)
            let g <- evaluate[i, k](right)
            return x -> Both(f(x), g(x))

define compare(q : Queue) : Bool !{} =
    let term = Pair(Then(RenameState, ReadPreference), Then(ReadPreference, RenameSite))
    let f <- evaluate[AState, Together(ASite, ASite)](term)
    let result <- f(Q(q))
    let Both(R(x), R(y)) = result
    Ref.eq(x, y)

test "reading a renamed preference commutes for either cache state and either site" =
    expect compare(ACold)
    expect compare(AWarm)
    expect compare(BCold)
    expect compare(BWarm)
```
