"""Decompose word surprisal on a finite, common candidate support."""

from __future__ import annotations

from collections import defaultdict
import math

import didactic.api as dx


class ExpectationScores(dx.Model):
    word: float
    formal: float
    lexical: float
    unparsed_mass: float = 0.0
    observed_unparsed_mass: float = 0.0
    search_truncated: bool = False


def normalize(log_weights):
    """Return normalized candidate log probabilities."""
    if not log_weights or any(
        value != -math.inf and not math.isfinite(value)
        for value in log_weights.values()
    ):
        raise ValueError("Candidate log weights must be finite or negative infinity.")
    maximum = max(log_weights.values())
    if maximum == -math.inf:
        raise ValueError("Candidate support has zero total weight.")
    normalizer = math.log(
        math.fsum(math.exp(weight - maximum) for weight in log_weights.values())
    )
    return {word: weight - maximum - normalizer for word, weight in log_weights.items()}


def log_sum(terms):
    maximum = max(terms)
    return maximum + math.log(math.fsum(math.exp(term - maximum) for term in terms))


def score_expectations(log_weights, parser_probabilities, observed):
    """Return word, formal, and lexical surprisal on a common support."""
    groups = {word: word for word in parser_probabilities}
    return score_grouped(log_weights, parser_probabilities, groups, (observed,))[
        observed
    ]


def score_grouped(log_weights, distributions, groups, observed):
    """Share the parser posterior and prior across identical candidate groups.

    Every word belongs to one group. Group members share their conditional
    distribution over parser outcomes but have individual word probabilities.
    """
    if (
        log_weights.keys() != groups.keys()
        or set(groups.values()) != distributions.keys()
    ):
        raise ValueError("Model and parser candidate supports differ.")
    log_words = normalize(log_weights)
    if any(word not in log_words or log_words[word] == -math.inf for word in observed):
        raise ValueError("The observed word needs positive candidate mass.")
    needed = {
        outcome
        for word in observed
        for outcome, value in distributions[groups[word]].items()
        if value
    }
    group_members = defaultdict(list)
    for word, score in log_words.items():
        if score != -math.inf:
            group_members[groups[word]].append(score)
    contributors = defaultdict(list)
    unparsed = []
    for group, probabilities in distributions.items():
        if (
            not probabilities
            or any(
                not math.isfinite(prob) or prob < 0 for prob in probabilities.values()
            )
            or not math.isclose(math.fsum(probabilities.values()), 1, abs_tol=1e-9)
        ):
            raise ValueError(f"Invalid parser distribution for group {group!r}.")
        if group not in group_members:
            continue
        log_group = log_sum(group_members[group])
        unparsed.append(math.exp(log_group) * probabilities.get("unparsed", 0.0))
        for outcome, probability in probabilities.items():
            if probability and outcome in needed:
                contributors[outcome].append(log_group + math.log(probability))
    log_priors = {outcome: log_sum(terms) for outcome, terms in contributors.items()}
    unparsed_mass = math.fsum(unparsed)
    result = {}
    for word in observed:
        posterior = distributions[groups[word]]
        word_surprisal = -log_words[word]
        differences = []
        conditional = []
        for outcome, probability in posterior.items():
            if not probability:
                continue
            log_posterior = math.log(probability)
            log_prior = log_priors[outcome]
            differences.append(probability * (log_posterior - log_prior))
            conditional.append(
                probability * max(0.0, log_prior - log_words[word] - log_posterior)
            )
        formal = max(0.0, math.fsum(differences))
        lexical = math.fsum(conditional)
        if not math.isclose(
            formal + lexical, word_surprisal, rel_tol=0.0, abs_tol=1e-8
        ):
            raise ValueError("The score decomposition disagrees with word surprisal.")
        result[word] = ExpectationScores(
            word=word_surprisal,
            formal=formal,
            lexical=lexical,
            unparsed_mass=unparsed_mass,
            observed_unparsed_mass=posterior.get("unparsed", 0.0),
        )
    return result
