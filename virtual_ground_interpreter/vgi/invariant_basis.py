"""Exact hidden-basis block certificates and bounded joint-eigenspace discovery.

The verifier accepts arbitrary supplied common block bases. The discovery
routine is intentionally narrower: it exhaustively finds common eigenspaces
over the declared finite prime field, but only claims completeness when those
joint eigenspaces span the entire space. Failure to span is not a proof that
no invariant direct-sum decomposition exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from typing import Any, Iterable

from .linear_quotients import (
    FiniteDimensionalSpace,
    LinearAlgebraError,
    LinearMap,
    PrimeField,
    LinearSubspace,
    _exact_int,
    _rank,
    _rref,
)


class BasisDiscoveryError(ValueError):
    """Invalid basis witness or an inadmissible exhaustive search request."""


def _digest(value: Any) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BasisDiscoveryError("cannot fingerprint noncanonical basis data") from exc
    return sha256(payload).hexdigest()


def _matrix(columns: tuple[tuple[int, ...], ...], n: int) -> tuple[tuple[int, ...], ...]:
    if len(columns) != n or any(len(column) != n for column in columns):
        raise BasisDiscoveryError("basis must contain exactly n vectors of length n")
    return tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))


def _multiply(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
    p: int,
    rows: int,
    inner: int,
    columns: int,
) -> tuple[tuple[int, ...], ...]:
    if len(left) != rows or len(right) != inner:
        raise BasisDiscoveryError("internal matrix dimensions do not match")
    if any(len(row) != inner for row in left):
        raise BasisDiscoveryError("left matrix has an invalid inner dimension")
    if any(len(row) != columns for row in right):
        raise BasisDiscoveryError("right matrix has an invalid output dimension")
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(inner)) % p
              for j in range(columns))
        for i in range(rows)
    )


def _inverse(matrix: tuple[tuple[int, ...], ...], p: int) -> tuple[tuple[int, ...], ...]:
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise BasisDiscoveryError("basis matrix must be square")
    if n == 0:
        return ()
    identity = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
    augmented = [list(matrix[i]) + list(identity[i]) for i in range(n)]
    for column in range(n):
        pivot = next((r for r in range(column, n) if augmented[r][column] % p), None)
        if pivot is None:
            raise BasisDiscoveryError("candidate basis is singular over the declared field")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = pow(augmented[column][column] % p, p - 2, p)
        augmented[column] = [(x * scale) % p for x in augmented[column]]
        for r in range(n):
            if r == column:
                continue
            factor = augmented[r][column] % p
            if factor:
                augmented[r] = [
                    (x - factor * y) % p
                    for x, y in zip(augmented[r], augmented[column])
                ]
    return tuple(tuple(row[n:]) for row in augmented)


def _validate_operators(operators: Iterable[LinearMap]) -> tuple[LinearMap, ...]:
    if isinstance(operators, (str, bytes)):
        raise BasisDiscoveryError("operators must be a nonempty finite sequence")
    try:
        items = tuple(operators)
    except TypeError as exc:
        raise BasisDiscoveryError("operators must be a nonempty finite sequence") from exc
    if not items or any(not isinstance(item, LinearMap) for item in items):
        raise BasisDiscoveryError("at least one typed linear operator is required")
    first = items[0]
    if not first.is_endomorphism:
        raise BasisDiscoveryError("every operator must be an endomorphism")
    if any(not item.is_endomorphism or item.domain != first.domain for item in items):
        raise BasisDiscoveryError("all operators must share the exact same endomorphism space")
    return items


@dataclass(frozen=True, slots=True)
class BasisChangeCertificate:
    """Exact common invariant direct-sum decomposition in a supplied basis."""

    operator_fingerprints: tuple[str, ...]
    original_space: FiniteDimensionalSpace
    coordinate_space: FiniteDimensionalSpace
    basis_columns: tuple[tuple[int, ...], ...]
    inverse_rows: tuple[tuple[int, ...], ...]
    block_sizes: tuple[int, ...]
    transformed_operators: tuple[LinearMap, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operator_fingerprints", tuple(self.operator_fingerprints))
        object.__setattr__(self, "basis_columns", tuple(tuple(v) for v in self.basis_columns))
        object.__setattr__(self, "inverse_rows", tuple(tuple(row) for row in self.inverse_rows))
        object.__setattr__(self, "block_sizes", tuple(self.block_sizes))
        object.__setattr__(self, "transformed_operators", tuple(self.transformed_operators))
        object.__setattr__(self, "fingerprint", _digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "VGI-HiddenInvariantBasis-1",
            "operator_fingerprints": list(self.operator_fingerprints),
            "original_space": self.original_space.to_dict(),
            "coordinate_space": self.coordinate_space.to_dict(),
            "basis_columns": [list(v) for v in self.basis_columns],
            "inverse_rows": [list(row) for row in self.inverse_rows],
            "block_sizes": list(self.block_sizes),
            "transformed_operators": [op.to_dict() for op in self.transformed_operators],
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "fingerprint": self.fingerprint}


def certify_common_block_diagonalization(
    operators: Iterable[LinearMap],
    basis_columns: Iterable[Iterable[int]],
    block_sizes: Iterable[int],
) -> BasisChangeCertificate:
    """Certify a common direct-sum decomposition in a noncanonical basis.

    Columns of B are basis vectors in the original space. For each operator A,
    the transformed matrix is B^{-1} A B. Every cross-block coefficient must
    be exactly zero. The diagonal blocks may be arbitrary and need not commute.
    """
    items = _validate_operators(operators)
    first = items[0]
    n = first.domain.dimension
    p = first.field.modulus
    try:
        columns = tuple(tuple(v) for v in basis_columns)
        sizes = tuple(block_sizes)
    except TypeError as exc:
        raise BasisDiscoveryError("basis and block sizes must be finite sequences") from exc
    if any(type(x) is not int for vector in columns for x in vector):
        raise BasisDiscoveryError("basis coordinates must be exact integers")
    if any(type(size) is not int or size <= 0 for size in sizes) or sum(sizes) != n:
        raise BasisDiscoveryError("block sizes must be positive and sum to the ambient dimension")
    if len(columns) != n or any(len(vector) != n for vector in columns):
        raise BasisDiscoveryError("basis must contain n vectors of dimension n")
    canonical_columns = tuple(tuple(x % p for x in vector) for vector in columns)
    basis_rows = _matrix(canonical_columns, n)
    inverse_rows = _inverse(basis_rows, p)
    coordinate_space = FiniteDimensionalSpace(
        f"{first.domain.name}[hidden-basis]", n, first.field
    )
    basis_map = LinearMap("basis-map", coordinate_space, first.domain, basis_rows)
    inverse_map = LinearMap("inverse-basis-map", first.domain, coordinate_space, inverse_rows)
    transformed: list[LinearMap] = []
    for operator in items:
        # compose is written self after right: B^{-1} A B.
        result = inverse_map.compose(operator).compose(basis_map)
        offset = 0
        for size in sizes:
            end = offset + size
            for row in range(n):
                for column in range(n):
                    in_row = offset <= row < end
                    in_column = offset <= column < end
                    if in_row != in_column and result.rows[row][column] != 0:
                        raise BasisDiscoveryError(
                            "transformed operator has a nonzero cross-block coefficient"
                        )
            offset = end
        transformed.append(result)
    return BasisChangeCertificate(
        tuple(op.fingerprint for op in items), first.domain, coordinate_space,
        canonical_columns, inverse_rows, sizes, tuple(transformed),
    )


def verify_common_block_diagonalization(
    operators: Iterable[LinearMap],
    certificate: BasisChangeCertificate,
) -> bool:
    """Independently recompute inverse, conjugates, and every cross-block zero."""
    try:
        items = _validate_operators(operators)
    except BasisDiscoveryError:
        return False
    if not isinstance(certificate, BasisChangeCertificate):
        return False
    first = items[0]
    n = first.domain.dimension
    p = first.field.modulus
    if certificate.operator_fingerprints != tuple(op.fingerprint for op in items):
        return False
    if certificate.original_space != first.domain:
        return False
    if certificate.coordinate_space.dimension != n or certificate.coordinate_space.field != first.field:
        return False
    sizes = certificate.block_sizes
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes) or sum(sizes) != n:
        return False
    columns = certificate.basis_columns
    if len(columns) != n or any(len(vector) != n for vector in columns):
        return False
    if any(type(x) is not int or not 0 <= x < p for vector in columns for x in vector):
        return False
    try:
        basis_rows = _matrix(columns, n)
        inverse_rows = _inverse(basis_rows, p)
    except BasisDiscoveryError:
        return False
    if inverse_rows != certificate.inverse_rows:
        return False
    identity = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
    if _multiply(basis_rows, inverse_rows, p, n, n, n) != identity:
        return False
    if _multiply(inverse_rows, basis_rows, p, n, n, n) != identity:
        return False
    expected_coordinate_space = FiniteDimensionalSpace(
        f"{first.domain.name}[hidden-basis]", n, first.field
    )
    if certificate.coordinate_space != expected_coordinate_space:
        return False
    basis_map = LinearMap("basis-map", expected_coordinate_space, first.domain, basis_rows)
    inverse_map = LinearMap("inverse-basis-map", first.domain, expected_coordinate_space, inverse_rows)
    expected: list[LinearMap] = []
    try:
        for operator in items:
            result = inverse_map.compose(operator).compose(basis_map)
            offset = 0
            for size in sizes:
                end = offset + size
                for row in range(n):
                    for column in range(n):
                        if (offset <= row < end) != (offset <= column < end):
                            if result.rows[row][column] != 0:
                                return False
                offset = end
            expected.append(result)
    except (LinearAlgebraError, ValueError):
        return False
    if tuple(expected) != certificate.transformed_operators:
        return False
    return certificate.fingerprint == _digest(certificate._payload())


@dataclass(frozen=True, slots=True)
class JointEigenspace:
    """One joint eigenspace indexed by its tuple of operator eigenvalues."""

    eigenvalues: tuple[int, ...]
    basis: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class JointEigenspaceDiscovery:
    """Bounded exhaustive search result; partial never means impossible."""

    status: str
    operator_fingerprints: tuple[str, ...]
    scanned_projective_points: int
    total_projective_points: int
    eigenspaces: tuple[JointEigenspace, ...]
    spanned_dimension: int
    certificate: BasisChangeCertificate | None = None

    @property
    def complete(self) -> bool:
        return self.status == "complete"


def _projective_representatives(dimension: int, p: int):
    """Enumerate each projective direction once in O(number of directions).

    Choose the position of the first nonzero coordinate, set it to one,
    force all earlier coordinates to zero, and enumerate only the tail.
    This avoids scanning p**n ordinary vectors just to retain projective
    representatives.
    """
    for pivot in range(dimension):
        prefix = (0,) * pivot + (1,)
        for tail in product(range(p), repeat=dimension - pivot - 1):
            yield prefix + tuple(tail)


def discover_joint_eigenspace_blocks(
    operators: Iterable[LinearMap],
    *,
    max_projective_points: int = 100_000,
) -> JointEigenspaceDiscovery:
    """Exhaustively discover joint eigenspaces when they span the whole space.

    Search is finite and exact, but restricted to common eigenvectors over the
    supplied field. A non-complete result means the discovered joint eigenspaces
    did not span; it does not rule out larger invariant blocks, field extensions,
    or a direct-sum decomposition with no eigenvectors over GF(p).
    """
    items = _validate_operators(operators)
    _exact_int(max_projective_points, "projective-point search cap", 1)
    first = items[0]
    n = first.domain.dimension
    p = first.field.modulus
    if n < 1:
        raise BasisDiscoveryError("joint-eigenspace discovery requires positive dimension")
    total = (p**n - 1) // (p - 1)
    if total > max_projective_points:
        raise BasisDiscoveryError(
            f"search requires {total} projective points, above cap {max_projective_points}"
        )
    grouped: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    scanned = 0
    for vector in _projective_representatives(n, p):
        scanned += 1
        signature: list[int] = []
        common = True
        for operator in items:
            image = operator.apply(vector)
            pivot = next(index for index, value in enumerate(vector) if value)
            eigenvalue = image[pivot]  # representative has first nonzero entry 1
            if image != tuple((eigenvalue * value) % p for value in vector):
                common = False
                break
            signature.append(eigenvalue)
        if common:
            grouped.setdefault(tuple(signature), []).append(vector)

    eigenspaces: list[JointEigenspace] = []
    all_basis: list[tuple[int, ...]] = []
    for signature in sorted(grouped):
        basis, _ = _rref(grouped[signature], n, p)
        eigenspaces.append(JointEigenspace(signature, basis))
        all_basis.extend(basis)
    spanned = _rank(all_basis, n, p)
    certificate = None
    status = "partial"
    if spanned == n and sum(len(item.basis) for item in eigenspaces) == n:
        sizes = tuple(len(item.basis) for item in eigenspaces)
        columns = tuple(vector for item in eigenspaces for vector in item.basis)
        certificate = certify_common_block_diagonalization(items, columns, sizes)
        status = "complete"
    return JointEigenspaceDiscovery(
        status, tuple(op.fingerprint for op in items), scanned, total,
        tuple(eigenspaces), spanned, certificate,
    )


def verify_joint_eigenspace_discovery(
    operators: Iterable[LinearMap],
    discovery: JointEigenspaceDiscovery,
) -> bool:
    """Verify every eigenspace claim and, when complete, its full basis certificate."""
    try:
        items = _validate_operators(operators)
    except BasisDiscoveryError:
        return False
    if not isinstance(discovery, JointEigenspaceDiscovery):
        return False
    if discovery.operator_fingerprints != tuple(op.fingerprint for op in items):
        return False
    p = items[0].field.modulus
    n = items[0].domain.dimension
    expected_total = (p**n - 1) // (p - 1) if n else 0
    if (n < 1 or discovery.total_projective_points != expected_total
            or discovery.scanned_projective_points != expected_total
            or discovery.status not in ("complete", "partial")):
        return False
    signatures = tuple(block.eigenvalues for block in discovery.eigenspaces)
    if signatures != tuple(sorted(set(signatures))):
        return False
    for eigenspace in discovery.eigenspaces:
        if len(eigenspace.eigenvalues) != len(items):
            return False
        if any(type(value) is not int or not 0 <= value < p for value in eigenspace.eigenvalues):
            return False
        canonical, _ = _rref(eigenspace.basis, n, p)
        if canonical != eigenspace.basis:
            return False
        if not canonical:
            return False
        for vector in canonical:
            for operator, eigenvalue in zip(items, eigenspace.eigenvalues):
                expected = tuple((eigenvalue * x) % p for x in vector)
                if operator.apply(vector) != expected:
                    return False
    combined = tuple(vector for block in discovery.eigenspaces for vector in block.basis)
    spanned = _rank(combined, n, p)
    basis_count = sum(len(block.basis) for block in discovery.eigenspaces)
    if spanned != discovery.spanned_dimension or spanned != basis_count:
        return False
    if discovery.status == "complete":
        if spanned != n or discovery.certificate is None:
            return False
        if discovery.certificate.basis_columns != combined:
            return False
        if discovery.certificate.block_sizes != tuple(
            len(block.basis) for block in discovery.eigenspaces
        ):
            return False
        return verify_common_block_diagonalization(items, discovery.certificate)
    return discovery.status == "partial" and discovery.certificate is None and spanned < n
