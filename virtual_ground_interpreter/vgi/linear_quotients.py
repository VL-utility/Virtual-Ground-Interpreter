"""Exact finite-field invariant subspaces and induced quotient operators.

This module is deliberately separate from VGI's Z/mZ operator backend:
the scalar ring here is a prime field GF(p), so every nonzero scalar is
invertible. A T-invariant linear subspace is exactly a submodule for the
polynomial action F_p[t] given by the rule t.v = T(v).

Certificates are exact finite computations. Their fingerprints identify
canonical artifacts; they are not signatures or external attestations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isqrt
from typing import Any, Iterable


_MAX_PRIME = 2**31 - 1


class LinearAlgebraError(ValueError):
    """Invalid finite field, typed linear map, subspace, or quotient claim."""


def _exact_int(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise LinearAlgebraError(f"{label} must be an integer >= {minimum}")
    return value


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value in (2, 3):
        return True
    if value % 2 == 0 or value % 3 == 0:
        return False
    candidate = 5
    step = 2
    limit = isqrt(value)
    while candidate <= limit:
        if value % candidate == 0:
            return False
        candidate += step
        step = 6 - step
    return True


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LinearAlgebraError("cannot fingerprint noncanonical data") from exc
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class PrimeField:
    """The prime field GF(p), with a bounded deterministic primality check."""

    modulus: int

    def __post_init__(self) -> None:
        _exact_int(self.modulus, "prime modulus", 2)
        if self.modulus > _MAX_PRIME:
            raise LinearAlgebraError(
                f"prime modulus is bounded by {_MAX_PRIME} in this reference"
            )
        if not _is_prime(self.modulus):
            raise LinearAlgebraError("modulus must be prime; composite rings are unsupported")

    def to_dict(self) -> dict[str, int | str]:
        return {"kind": "GF(p)", "modulus": self.modulus}


@dataclass(frozen=True, slots=True)
class FiniteDimensionalSpace:
    """A named finite-dimensional coordinate space over one prime field."""

    name: str
    dimension: int
    field: PrimeField

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise LinearAlgebraError("space name must be a nonempty trimmed string")
        _exact_int(self.dimension, "space dimension", 0)
        if not isinstance(self.field, PrimeField):
            raise LinearAlgebraError("space requires an explicit PrimeField")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "field": self.field.to_dict(),
        }


def _matrix_rows(
    rows: Iterable[Iterable[int]], codomain: FiniteDimensionalSpace,
    domain: FiniteDimensionalSpace,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(rows, (str, bytes)):
        raise LinearAlgebraError("matrix must be a finite sequence of rows")
    try:
        materialized = tuple(tuple(row) for row in rows)
    except TypeError as exc:
        raise LinearAlgebraError("matrix must contain finite rows") from exc
    if len(materialized) != codomain.dimension:
        raise LinearAlgebraError("matrix row count disagrees with codomain dimension")
    if any(len(row) != domain.dimension for row in materialized):
        raise LinearAlgebraError("matrix column count disagrees with domain dimension")
    if any(type(value) is not int for row in materialized for value in row):
        raise LinearAlgebraError("matrix coefficients must be exact integers")
    p = domain.field.modulus
    return tuple(tuple(value % p for value in row) for row in materialized)


@dataclass(frozen=True, slots=True)
class LinearMap:
    """An exact matrix map between explicitly named finite-dimensional spaces."""

    name: str
    domain: FiniteDimensionalSpace
    codomain: FiniteDimensionalSpace
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LinearAlgebraError("linear map requires a nonempty name")
        if not isinstance(self.domain, FiniteDimensionalSpace):
            raise LinearAlgebraError("linear map requires a typed domain")
        if not isinstance(self.codomain, FiniteDimensionalSpace):
            raise LinearAlgebraError("linear map requires a typed codomain")
        if self.domain.field != self.codomain.field:
            raise LinearAlgebraError("linear maps cannot silently change fields")
        object.__setattr__(
            self, "rows", _matrix_rows(self.rows, self.codomain, self.domain)
        )

    @property
    def field(self) -> PrimeField:
        return self.domain.field

    @property
    def is_endomorphism(self) -> bool:
        return self.domain == self.codomain

    def apply(self, vector: Iterable[int]) -> tuple[int, ...]:
        if isinstance(vector, (str, bytes)):
            raise LinearAlgebraError("vector must be a finite coordinate sequence")
        try:
            values = tuple(vector)
        except TypeError as exc:
            raise LinearAlgebraError("vector must be finite") from exc
        if len(values) != self.domain.dimension or any(type(x) is not int for x in values):
            raise LinearAlgebraError("vector does not match the typed domain")
        p = self.field.modulus
        canonical = tuple(x % p for x in values)
        return tuple(sum(a * b for a, b in zip(row, canonical)) % p for row in self.rows)

    def compose(self, right: "LinearMap", name: str | None = None) -> "LinearMap":
        """Return self after right; the right-hand map acts first."""
        if not isinstance(right, LinearMap) or self.domain != right.codomain:
            raise LinearAlgebraError("linear-map composition has incompatible frames")
        p = self.field.modulus
        rows = _matmul(
            self.rows, right.rows, p,
            self.codomain.dimension, self.domain.dimension, right.domain.dimension,
        )
        return LinearMap(name or f"{self.name}∘{right.name}", right.domain, self.codomain, rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain.to_dict(),
            "codomain": self.codomain.to_dict(),
            "rows": [list(row) for row in self.rows],
        }

    @property
    def fingerprint(self) -> str:
        return _digest(self.to_dict())


def _rref(
    rows: Iterable[Iterable[int]], columns: int, p: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Return canonical reduced row-echelon form and pivot-column indices."""
    materialized = [list(row) for row in rows]
    if any(len(row) != columns for row in materialized):
        raise LinearAlgebraError("row width mismatch during elimination")
    if any(type(x) is not int for row in materialized for x in row):
        raise LinearAlgebraError("row entries must be exact integers")
    matrix = [[x % p for x in row] for row in materialized]
    pivot_row = 0
    pivots: list[int] = []
    for column in range(columns):
        selected = next(
            (index for index in range(pivot_row, len(matrix))
             if matrix[index][column] != 0),
            None,
        )
        if selected is None:
            continue
        matrix[pivot_row], matrix[selected] = matrix[selected], matrix[pivot_row]
        inverse = pow(matrix[pivot_row][column], p - 2, p)
        matrix[pivot_row] = [(x * inverse) % p for x in matrix[pivot_row]]
        for index in range(len(matrix)):
            if index == pivot_row:
                continue
            multiplier = matrix[index][column]
            if multiplier:
                matrix[index] = [
                    (x - multiplier * y) % p
                    for x, y in zip(matrix[index], matrix[pivot_row])
                ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(matrix):
            break
    return tuple(tuple(row) for row in matrix[:pivot_row]), tuple(pivots)


def _rank(rows: Iterable[Iterable[int]], columns: int, p: int) -> int:
    return len(_rref(rows, columns, p)[1])


def _matmul(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
    p: int,
    rows: int,
    inner: int,
    columns: int,
) -> tuple[tuple[int, ...], ...]:
    """Multiply matrices with explicit dimensions, including zero-sized axes."""
    if len(left) != rows or len(right) != inner:
        raise LinearAlgebraError("internal matrix dimensions are inconsistent")
    if any(len(row) != inner for row in left):
        raise LinearAlgebraError("left matrix has an invalid inner dimension")
    if any(len(row) != columns for row in right):
        raise LinearAlgebraError("right matrix has an invalid output dimension")
    return tuple(
        tuple(
            sum(left[i][k] * right[k][j] for k in range(inner)) % p
            for j in range(columns)
        )
        for i in range(rows)
    )


def _identity(size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(i == j) for j in range(size)) for i in range(size))


def _inverse(
    matrix: tuple[tuple[int, ...], ...], p: int, size: int,
) -> tuple[tuple[int, ...], ...]:
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise LinearAlgebraError("basis matrix must be square")
    if size == 0:
        return ()
    augmented = [
        list(matrix[row]) + list(_identity(size)[row])
        for row in range(size)
    ]
    pivot_row = 0
    for column in range(size):
        selected = next(
            (index for index in range(pivot_row, size)
             if augmented[index][column] % p != 0),
            None,
        )
        if selected is None:
            raise LinearAlgebraError("basis vectors are linearly dependent")
        augmented[pivot_row], augmented[selected] = augmented[selected], augmented[pivot_row]
        inverse = pow(augmented[pivot_row][column] % p, p - 2, p)
        augmented[pivot_row] = [(x * inverse) % p for x in augmented[pivot_row]]
        for index in range(size):
            if index != pivot_row:
                multiplier = augmented[index][column] % p
                if multiplier:
                    augmented[index] = [
                        (x - multiplier * y) % p
                        for x, y in zip(augmented[index], augmented[pivot_row])
                    ]
        pivot_row += 1
    return tuple(tuple(row[size:]) for row in augmented)


def _columns_to_rows(columns: tuple[tuple[int, ...], ...], size: int) -> tuple[tuple[int, ...], ...]:
    if len(columns) != size or any(len(column) != size for column in columns):
        raise LinearAlgebraError("basis must contain exactly dimension-many columns")
    return tuple(tuple(columns[j][i] for j in range(size)) for i in range(size))


@dataclass(frozen=True, slots=True)
class LinearSubspace:
    """A subspace represented by its canonical reduced-row-echelon basis."""

    ambient: FiniteDimensionalSpace
    basis: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ambient, FiniteDimensionalSpace):
            raise LinearAlgebraError("subspace requires an ambient coordinate space")
        p = self.ambient.field.modulus
        canonical, _ = _rref(self.basis, self.ambient.dimension, p)
        object.__setattr__(self, "basis", canonical)

    @property
    def dimension(self) -> int:
        return len(self.basis)

    def contains(self, vector: Iterable[int]) -> bool:
        if isinstance(vector, (str, bytes)):
            raise LinearAlgebraError("vector must be a finite coordinate sequence")
        try:
            values = tuple(vector)
        except TypeError as exc:
            raise LinearAlgebraError("vector must be finite") from exc
        if len(values) != self.ambient.dimension or any(type(x) is not int for x in values):
            raise LinearAlgebraError("vector does not match the ambient space")
        p = self.ambient.field.modulus
        return _rank(self.basis + (tuple(x % p for x in values),),
                     self.ambient.dimension, p) == self.dimension

    def to_dict(self) -> dict[str, Any]:
        return {
            "ambient": self.ambient.to_dict(),
            "basis": [list(row) for row in self.basis],
        }

    @property
    def fingerprint(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class InvariantSubspaceCertificate:
    """A replayable exact witness that an operator preserves a subspace."""

    operator_fingerprint: str
    subspace_fingerprint: str
    basis_images: tuple[tuple[int, ...], ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        images = tuple(tuple(row) for row in self.basis_images)
        if any(type(x) is not int for row in images for x in row):
            raise LinearAlgebraError("certificate images must be exact integer vectors")
        object.__setattr__(self, "basis_images", images)
        object.__setattr__(self, "fingerprint", _digest({
            "schema": "VGI-InvariantSubspaceCertificate-1",
            "operator": self.operator_fingerprint,
            "subspace": self.subspace_fingerprint,
            "basis_images": [list(row) for row in images],
        }))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "VGI-InvariantSubspaceCertificate-1",
            "operator_fingerprint": self.operator_fingerprint,
            "subspace_fingerprint": self.subspace_fingerprint,
            "basis_images": [list(row) for row in self.basis_images],
            "fingerprint": self.fingerprint,
        }


def certify_invariant_subspace(
    operator: LinearMap, subspace: LinearSubspace,
) -> InvariantSubspaceCertificate:
    """Construct an exact certificate, refusing a non-invariant subspace."""
    if not isinstance(operator, LinearMap) or not operator.is_endomorphism:
        raise LinearAlgebraError("invariant subspace requires an endomorphism")
    if not isinstance(subspace, LinearSubspace) or subspace.ambient != operator.domain:
        raise LinearAlgebraError("subspace and operator ambient spaces disagree")
    images = tuple(operator.apply(vector) for vector in subspace.basis)
    if any(not subspace.contains(image) for image in images):
        raise LinearAlgebraError("operator does not preserve the proposed subspace")
    return InvariantSubspaceCertificate(
        operator.fingerprint, subspace.fingerprint, images
    )


def verify_invariant_subspace_certificate(
    operator: LinearMap,
    subspace: LinearSubspace,
    certificate: InvariantSubspaceCertificate,
) -> bool:
    """Independently recompute every basis image and check subspace membership."""
    if (not isinstance(operator, LinearMap) or not operator.is_endomorphism
            or not isinstance(subspace, LinearSubspace)
            or subspace.ambient != operator.domain
            or not isinstance(certificate, InvariantSubspaceCertificate)):
        return False
    if (certificate.operator_fingerprint != operator.fingerprint
            or certificate.subspace_fingerprint != subspace.fingerprint):
        return False
    expected = tuple(operator.apply(vector) for vector in subspace.basis)
    if certificate.basis_images != expected:
        return False
    if any(not subspace.contains(image) for image in expected):
        return False
    expected_digest = _digest({
        "schema": "VGI-InvariantSubspaceCertificate-1",
        "operator": operator.fingerprint,
        "subspace": subspace.fingerprint,
        "basis_images": [list(row) for row in expected],
    })
    return certificate.fingerprint == expected_digest


@dataclass(frozen=True, slots=True)
class QuotientConstruction:
    """The quotient map, a complement section, and the induced operator.

    Coordinates are chosen by extending the subspace basis to a full basis.
    The projection forgets the first dim(M) coordinates; its kernel is M.
    """

    operator_fingerprint: str
    subspace_fingerprint: str
    invariant_certificate: InvariantSubspaceCertificate
    quotient_space: FiniteDimensionalSpace
    basis_columns: tuple[tuple[int, ...], ...]
    projection: LinearMap
    section: LinearMap
    induced_operator: LinearMap
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        columns = tuple(tuple(column) for column in self.basis_columns)
        object.__setattr__(self, "basis_columns", columns)
        object.__setattr__(self, "fingerprint", _digest({
            "schema": "VGI-LinearQuotient-1",
            "operator": self.operator_fingerprint,
            "subspace": self.subspace_fingerprint,
            "invariant_certificate": self.invariant_certificate.fingerprint,
            "quotient_space": self.quotient_space.to_dict(),
            "basis_columns": [list(column) for column in columns],
            "projection": self.projection.to_dict(),
            "section": self.section.to_dict(),
            "induced_operator": self.induced_operator.to_dict(),
        }))

    def project(self, vector: Iterable[int]) -> tuple[int, ...]:
        return self.projection.apply(vector)

    def lift(self, quotient_vector: Iterable[int]) -> tuple[int, ...]:
        """Choose the complement representative of a quotient coordinate."""
        return self.section.apply(quotient_vector)

    def advance(self, quotient_vector: Iterable[int]) -> tuple[int, ...]:
        return self.induced_operator.apply(quotient_vector)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "VGI-LinearQuotient-1",
            "operator_fingerprint": self.operator_fingerprint,
            "subspace_fingerprint": self.subspace_fingerprint,
            "invariant_certificate": self.invariant_certificate.to_dict(),
            "quotient_space": self.quotient_space.to_dict(),
            "basis_columns": [list(column) for column in self.basis_columns],
            "projection": self.projection.to_dict(),
            "section": self.section.to_dict(),
            "induced_operator": self.induced_operator.to_dict(),
            "fingerprint": self.fingerprint,
        }


def _extend_basis(
    subspace: LinearSubspace,
) -> tuple[tuple[int, ...], ...]:
    """Keep the canonical subspace basis first, then append standard basis vectors."""
    n = subspace.ambient.dimension
    p = subspace.ambient.field.modulus
    columns = list(subspace.basis)
    current_rank = len(columns)
    for index in range(n):
        candidate = tuple(int(i == index) for i in range(n))
        next_rank = _rank(tuple(columns) + (candidate,), n, p)
        if next_rank > current_rank:
            columns.append(candidate)
            current_rank = next_rank
        if current_rank == n:
            break
    if current_rank != n:
        raise LinearAlgebraError("could not extend the subspace basis to the ambient space")
    return tuple(columns)


def construct_quotient_operator(
    operator: LinearMap, subspace: LinearSubspace,
) -> QuotientConstruction:
    """Build V/M and the unique induced map when M is T-invariant.

    If pi: V -> V/M is the quotient projection, the constructed map T_bar
    satisfies pi after T equals T_bar after pi. The complement section is a
    coordinate convenience; the induced operator is independent of that choice.
    """
    certificate = certify_invariant_subspace(operator, subspace)
    n = operator.domain.dimension
    k = subspace.dimension
    qdim = n - k
    p = operator.field.modulus
    columns = _extend_basis(subspace)
    basis_matrix = _columns_to_rows(columns, n)
    inverse = _inverse(basis_matrix, p, n)
    quotient_space = FiniteDimensionalSpace(
        f"{operator.domain.name}/M", qdim, operator.field
    )
    projection_rows = tuple(inverse[k:])
    section_rows = tuple(
        tuple(columns[k + j][i] for j in range(qdim))
        for i in range(n)
    )
    projection = LinearMap(
        "quotient-projection", operator.domain, quotient_space, projection_rows
    )
    section = LinearMap(
        "quotient-section", quotient_space, operator.domain, section_rows
    )
    pa = _matmul(projection.rows, operator.rows, p, qdim, n, n)
    induced_rows = _matmul(pa, section.rows, p, qdim, n, qdim)
    induced = LinearMap(
        "induced-operator", quotient_space, quotient_space, induced_rows
    )
    return QuotientConstruction(
        operator.fingerprint, subspace.fingerprint, certificate,
        quotient_space, columns, projection, section, induced,
    )


def verify_quotient_operator(
    operator: LinearMap,
    subspace: LinearSubspace,
    quotient: QuotientConstruction,
) -> bool:
    """Independently verify the kernel, surjection, induced map, and square."""
    if (not isinstance(operator, LinearMap) or not operator.is_endomorphism
            or not isinstance(subspace, LinearSubspace)
            or subspace.ambient != operator.domain
            or not isinstance(quotient, QuotientConstruction)):
        return False
    if (quotient.operator_fingerprint != operator.fingerprint
            or quotient.subspace_fingerprint != subspace.fingerprint
            or not verify_invariant_subspace_certificate(
                operator, subspace, quotient.invariant_certificate
            )):
        return False

    n = operator.domain.dimension
    k = subspace.dimension
    qdim = n - k
    p = operator.field.modulus
    if quotient.quotient_space.dimension != qdim:
        return False
    if quotient.quotient_space.field != operator.field:
        return False
    if quotient.projection.domain != operator.domain:
        return False
    if quotient.projection.codomain != quotient.quotient_space:
        return False
    if quotient.section.domain != quotient.quotient_space:
        return False
    if quotient.section.codomain != operator.domain:
        return False
    if quotient.induced_operator.domain != quotient.quotient_space:
        return False
    if quotient.induced_operator.codomain != quotient.quotient_space:
        return False

    columns = quotient.basis_columns
    if len(columns) != n or any(len(column) != n for column in columns):
        return False
    if columns[:k] != subspace.basis:
        return False
    try:
        basis_matrix = _columns_to_rows(columns, n)
        inverse = _inverse(basis_matrix, p, n)
    except LinearAlgebraError:
        return False
    if _rank(columns, n, p) != n:
        return False

    expected_projection = tuple(inverse[k:])
    expected_section = tuple(
        tuple(columns[k + j][i] for j in range(qdim))
        for i in range(n)
    )
    if quotient.projection.rows != expected_projection:
        return False
    if quotient.section.rows != expected_section:
        return False

    # pi after section is the identity, so pi is surjective and ker(pi) = M.
    ps = _matmul(quotient.projection.rows, quotient.section.rows,
                 p, qdim, n, qdim)
    if ps != _identity(qdim):
        return False

    # T_bar = pi after T after section.
    pa = _matmul(quotient.projection.rows, operator.rows, p, qdim, n, n)
    expected_induced = _matmul(pa, quotient.section.rows, p, qdim, n, qdim)
    if quotient.induced_operator.rows != expected_induced:
        return False

    # The commuting square: pi after T = T_bar after pi.
    left = pa
    right = _matmul(quotient.induced_operator.rows, quotient.projection.rows,
                    p, qdim, qdim, n)
    if left != right:
        return False

    expected_fingerprint = _digest({
        "schema": "VGI-LinearQuotient-1",
        "operator": operator.fingerprint,
        "subspace": subspace.fingerprint,
        "invariant_certificate": quotient.invariant_certificate.fingerprint,
        "quotient_space": quotient.quotient_space.to_dict(),
        "basis_columns": [list(column) for column in columns],
        "projection": quotient.projection.to_dict(),
        "section": quotient.section.to_dict(),
        "induced_operator": quotient.induced_operator.to_dict(),
    })
    return quotient.fingerprint == expected_fingerprint


def _nullspace(
    rows: Iterable[Iterable[int]], columns: int, p: int,
) -> tuple[tuple[int, ...], ...]:
    reduced, pivots = _rref(rows, columns, p)
    free_columns = tuple(column for column in range(columns) if column not in pivots)
    basis: list[tuple[int, ...]] = []
    for free in free_columns:
        vector = [0] * columns
        vector[free] = 1
        for row_index, pivot in enumerate(pivots):
            vector[pivot] = (-reduced[row_index][free]) % p
        basis.append(tuple(vector))
    return tuple(basis)


def observability_matrix(operator: LinearMap, observation: LinearMap) -> LinearMap:
    """Stack H, H T, ..., H T^(n-1), using the finite-dimensional bound."""
    if (not isinstance(operator, LinearMap) or not operator.is_endomorphism
            or not isinstance(observation, LinearMap)
            or observation.domain != operator.domain):
        raise LinearAlgebraError("observability requires T:V->V and H:V->Y")
    n = operator.domain.dimension
    p = operator.field.modulus
    current = observation.rows
    stacked: list[tuple[int, ...]] = []
    for _ in range(n):
        stacked.extend(current)
        current = _matmul(
            current, operator.rows, p,
            observation.codomain.dimension, n, n,
        )
    codomain = FiniteDimensionalSpace(
        f"Obs({operator.domain.name})", n * observation.codomain.dimension,
        operator.field,
    )
    return LinearMap("observability-matrix", operator.domain, codomain, tuple(stacked))


def unobservable_subspace(
    operator: LinearMap, observation: LinearMap,
) -> LinearSubspace:
    """Return the largest T-invariant subspace contained in ker(H).

    It is the nullspace of the finite observability matrix
    [H; H T; ...; H T^(n-1)]. Cayley-Hamilton makes the first n powers
    sufficient for every future time, over any prime field.
    """
    matrix = observability_matrix(operator, observation)
    basis = _nullspace(
        matrix.rows, operator.domain.dimension, operator.field.modulus
    )
    return LinearSubspace(operator.domain, basis)
