"""Run the exhaustive common-invariant-module decomposition controls."""
from __future__ import annotations

import json

from vgi import (
    FiniteDimensionalSpace,
    LinearMap,
    PrimeField,
    discover_common_invariant_decomposition,
    discover_joint_eigenspace_blocks,
    verify_common_invariant_module_decomposition,
)


def main() -> None:
    field = PrimeField(5)
    original = FiniteDimensionalSpace("V", 3, field)
    coordinates = FiniteDimensionalSpace("C", 3, field)
    b_rows = ((2, 4, 0), (2, 2, 2), (4, 4, 2))
    binv_rows = ((2, 4, 1), (3, 3, 2), (0, 1, 2))
    basis = LinearMap("B", coordinates, original, b_rows)
    inverse = LinearMap("B^-1", original, coordinates, binv_rows)
    irreducible_plus_scalar = LinearMap(
        "D",
        coordinates,
        coordinates,
        ((0, 3, 0), (1, 0, 0), (0, 0, 1)),
    )
    dense = basis.compose(irreducible_plus_scalar).compose(inverse)

    eigen_search = discover_joint_eigenspace_blocks((dense,))
    module_search = discover_common_invariant_decomposition((dense,))
    assert eigen_search.status == "partial"
    assert module_search.status == "decomposable"
    assert verify_common_invariant_module_decomposition((dense,), module_search)

    binary = PrimeField(2)
    jordan_space = FiniteDimensionalSpace("J", 2, binary)
    jordan = LinearMap("Jordan", jordan_space, jordan_space, ((1, 1), (0, 1)))
    jordan_result = discover_common_invariant_decomposition((jordan,))
    assert jordan_result.status == "indecomposable"
    assert jordan_result.invariant_subspace_counts[1] == 1
    assert verify_common_invariant_module_decomposition((jordan,), jordan_result)

    report = {
        "schema": "VGI-CommonInvariantModule-Demo-1",
        "hidden_irreducible_factor": {
            "field": "GF(5)",
            "dense_operator": dense.to_dict(),
            "joint_eigenspace_status": eigen_search.status,
            "joint_eigenspace_span_dimension": eigen_search.spanned_dimension,
            "module_decomposition_status": module_search.status,
            "enumerated_subspaces": module_search.enumerated_subspaces,
            "total_subspaces": module_search.total_subspaces,
            "invariant_subspace_counts_by_dimension": list(
                module_search.invariant_subspace_counts
            ),
            "summand_dimensions": [
                module_search.left_subspace.dimension,
                module_search.right_subspace.dimension,
            ],
            "verified": True,
        },
        "indecomposable_jordan_control": {
            "field": "GF(2)",
            "status": jordan_result.status,
            "invariant_subspace_counts_by_dimension": list(
                jordan_result.invariant_subspace_counts
            ),
            "interpretation": (
                "indecomposable but not irreducible: a proper invariant line "
                "exists, but no invariant complement exists"
            ),
            "verified": True,
        },
        "scope": (
            "Complete only within the finite prime-field model and the "
            "exhausted Gaussian-binomial search bound."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
