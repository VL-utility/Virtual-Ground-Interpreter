"""Finite-field invariant subspaces and their exact behavioral quotient bridge."""
from dataclasses import replace
from itertools import product
import unittest

from vgi.linear_quotients import (
    FiniteDimensionalSpace,
    LinearAlgebraError,
    LinearMap,
    LinearSubspace,
    PrimeField,
    certify_invariant_subspace,
    construct_quotient_operator,
    observability_matrix,
    unobservable_subspace,
    verify_invariant_subspace_certificate,
    verify_quotient_operator,
)
from vgi.relational import ObserverContext, refinement_series
from vgi.transitions import (
    GroundTransitionSystem,
    TransitionObservation,
    TransitionOutcome,
)


def state_name(vector):
    return "v" + "".join(str(value) for value in vector)


def linear_transition_ground(operator, observation):
    """Finite fixture: one transition action x -> T x and output H x."""
    p = operator.field.modulus
    vectors = tuple(product(range(p), repeat=operator.domain.dimension))
    states = tuple(state_name(vector) for vector in vectors)
    observations = tuple(
        TransitionObservation(
            source=state_name(vector),
            action="advance",
            outcomes=(
                TransitionOutcome(
                    target=state_name(operator.apply(vector)),
                    output=observation.apply(vector),
                ),
            ),
        )
        for vector in vectors
    )
    channels = tuple(f"visible_{index}" for index in range(observation.codomain.dimension))
    return GroundTransitionSystem(
        states=states,
        actions=("advance",),
        initial_state=state_name((0,) * operator.domain.dimension),
        channels=channels,
        observations=observations,
    ), vectors


class FiniteFieldInvariantQuotientTests(unittest.TestCase):
    def setUp(self):
        self.field = PrimeField(2)
        self.space = FiniteDimensionalSpace("V", 3, self.field)
        self.operator = LinearMap(
            "shear",
            self.space,
            self.space,
            (
                (1, 1, 0),
                (0, 1, 0),
                (0, 0, 1),
            ),
        )

    def test_prime_field_rejects_composite_moduli(self):
        for modulus in (0, 1, 4, 8, 9, 15, 21):
            with self.subTest(modulus=modulus):
                with self.assertRaises(LinearAlgebraError):
                    PrimeField(modulus)

    def test_invariance_certificate_is_exact_and_operator_bound(self):
        subspace = LinearSubspace(self.space, ((0, 0, 1), (0, 0, 2)))
        self.assertEqual(subspace.dimension, 1)
        self.assertTrue(subspace.contains((0, 0, 1)))
        self.assertFalse(subspace.contains((1, 0, 0)))

        certificate = certify_invariant_subspace(self.operator, subspace)
        self.assertTrue(
            verify_invariant_subspace_certificate(self.operator, subspace, certificate)
        )
        other_operator = LinearMap(
            "different",
            self.space,
            self.space,
            ((1, 1, 1), (0, 1, 0), (0, 0, 1)),
        )
        self.assertFalse(
            verify_invariant_subspace_certificate(other_operator, subspace, certificate)
        )

    def test_non_invariant_candidate_is_refused(self):
        non_invariant = LinearSubspace(self.space, ((0, 1, 0),))
        with self.assertRaises(LinearAlgebraError):
            certify_invariant_subspace(self.operator, non_invariant)
        with self.assertRaises(LinearAlgebraError):
            construct_quotient_operator(self.operator, non_invariant)

    def test_quotient_operator_commutes_for_every_vector(self):
        subspace = LinearSubspace(self.space, ((0, 0, 1),))
        quotient = construct_quotient_operator(self.operator, subspace)
        self.assertEqual(quotient.quotient_space.dimension, 2)
        self.assertTrue(verify_quotient_operator(self.operator, subspace, quotient))

        for vector in product(range(2), repeat=3):
            projected_after = quotient.project(self.operator.apply(vector))
            advanced_after = quotient.advance(quotient.project(vector))
            self.assertEqual(projected_after, advanced_after)

        for representative in product(range(2), repeat=3):
            for member in product(range(2), repeat=3):
                if subspace.contains(member):
                    shifted = tuple((a + b) % 2 for a, b in zip(representative, member))
                    self.assertEqual(quotient.project(representative), quotient.project(shifted))

    def test_corrupted_induced_operator_fails_independent_verification(self):
        subspace = LinearSubspace(self.space, ((0, 0, 1),))
        quotient = construct_quotient_operator(self.operator, subspace)
        bad_map = LinearMap(
            "forged-induced",
            quotient.quotient_space,
            quotient.quotient_space,
            ((1, 0), (1, 1)),
        )
        forged = replace(quotient, induced_operator=bad_map)
        self.assertFalse(verify_quotient_operator(self.operator, subspace, forged))

    def test_non_coordinate_invariant_line_over_five_element_field(self):
        field = PrimeField(5)
        space = FiniteDimensionalSpace("W", 2, field)
        operator = LinearMap(
            "dense-symmetric",
            space,
            space,
            ((2, 1), (1, 2)),
        )
        # This invariant line is not a coordinate axis.
        subspace = LinearSubspace(space, ((1, 1),))
        certificate = certify_invariant_subspace(operator, subspace)
        quotient = construct_quotient_operator(operator, subspace)
        self.assertTrue(verify_invariant_subspace_certificate(operator, subspace, certificate))
        self.assertTrue(verify_quotient_operator(operator, subspace, quotient))
        self.assertEqual(quotient.quotient_space.dimension, 1)
        for vector in product(range(5), repeat=2):
            self.assertEqual(
                quotient.project(operator.apply(vector)),
                quotient.advance(quotient.project(vector)),
            )

    def test_zero_and_full_subspaces_have_valid_quotients(self):
        zero = LinearSubspace(self.space, ())
        identity_quotient = construct_quotient_operator(self.operator, zero)
        self.assertEqual(identity_quotient.quotient_space.dimension, 3)
        self.assertTrue(verify_quotient_operator(self.operator, zero, identity_quotient))
        for vector in product(range(2), repeat=3):
            self.assertEqual(identity_quotient.project(vector), vector)

        full = LinearSubspace(self.space, ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        zero_quotient = construct_quotient_operator(self.operator, full)
        self.assertEqual(zero_quotient.quotient_space.dimension, 0)
        self.assertTrue(verify_quotient_operator(self.operator, full, zero_quotient))
        self.assertEqual(zero_quotient.project((1, 1, 1)), ())
        self.assertEqual(zero_quotient.advance(()), ())

    def test_unobservable_subspace_is_largest_invariant_subspace_in_kernel(self):
        output_space = FiniteDimensionalSpace("Y", 1, self.field)
        observation = LinearMap("read-first-coordinate", self.space, output_space, ((1, 0, 0),))
        matrix = observability_matrix(self.operator, observation)
        self.assertEqual(matrix.codomain.dimension, 3)

        unobservable = unobservable_subspace(self.operator, observation)
        self.assertEqual(unobservable.dimension, 1)
        self.assertTrue(unobservable.contains((0, 0, 1)))
        self.assertFalse(unobservable.contains((0, 1, 0)))
        self.assertTrue(all(observation.apply(v) == (0,) for v in unobservable.basis))
        self.assertTrue(all(unobservable.contains(self.operator.apply(v)) for v in unobservable.basis))

    def test_linear_quotient_matches_vgi_observer_behavioral_quotient(self):
        output_space = FiniteDimensionalSpace("Y", 1, self.field)
        observation = LinearMap("sensor", self.space, output_space, ((1, 0, 0),))
        hidden = unobservable_subspace(self.operator, observation)
        linear_quotient = construct_quotient_operator(self.operator, hidden)

        ground, vectors = linear_transition_ground(self.operator, observation)
        observer = ObserverContext("one-sensor", ("advance",), ("visible_0",))
        behavioral = refinement_series(
            ground, observer, max_horizon=self.space.dimension, stop_when_stable=False
        )[-1]

        linear_classes = {}
        for vector in vectors:
            linear_classes.setdefault(linear_quotient.project(vector), set()).add(state_name(vector))
        linear_partition = {frozenset(group) for group in linear_classes.values()}
        behavioral_partition = {frozenset(group) for group in behavioral.classes}

        self.assertEqual(linear_partition, behavioral_partition)
        self.assertEqual(linear_quotient.quotient_space.dimension, 2)
        self.assertEqual(behavioral.class_count, 4)
        self.assertTrue(verify_quotient_operator(self.operator, hidden, linear_quotient))

    def test_behavioral_equivalence_is_not_always_a_linear_quotient(self):
        # Identity dynamics plus a point-indicator sensor yields class sizes 1 and 7.
        # Linear-subspace quotient classes are cosets and must all have equal
        # prime-power cardinality; this behavioral partition cannot be one.
        states = tuple(state_name(vector) for vector in product(range(2), repeat=3))
        observations = tuple(
            TransitionObservation(
                source=state,
                action="hold",
                outcomes=(
                    TransitionOutcome(
                        target=state,
                        output=(int(state == state_name((1, 0, 0))),),
                    ),
                ),
            )
            for state in states
        )
        system = GroundTransitionSystem(
            states=states,
            actions=("hold",),
            initial_state=state_name((0, 0, 0)),
            channels=("point-indicator",),
            observations=observations,
        )
        observer = ObserverContext("point-sensor", ("hold",), ("point-indicator",))
        quotient = refinement_series(system, observer, 1)[-1]
        sizes = sorted(len(group) for group in quotient.classes)
        self.assertEqual(sizes, [1, 7])
        self.assertFalse(all(size in (1, 2, 4, 8) for size in sizes))


if __name__ == "__main__":
    unittest.main()
