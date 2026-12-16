"""
A node that stores a matrix multiplication product over other symbolic nodes.
"""

from __future__ import annotations

import typing

from qutip.core.dimensions import Field

from .core import SymbolicArgsType, SymbolicNode, SymbolicType

if typing.TYPE_CHECKING:
    from collections.abc import Iterable

STYPE = SymbolicType.MATMUL.value
ARGS_TYPE = SymbolicArgsType.MATMUL


def from_factors(
    factors: Iterable[SymbolicNode],
    *,
    metadata: dict | None = None,
):
    """
    Construct a MATMUL node from factors.

    Parameters
    ----------
    factors: Iterable[SymbolicNode]
       The nodes that make up the matrix multiplication product.
    metadata: dict or None
       The metadata for the node.

    Note
    ----
    There must be at least one factor so that the dimensions of
    the product can be determined. The dimensions of the factors must
    be compatible.

    Dimensions are compatible if the input and output dimensions of
    adjacent factors are the same, or if the dimension is `Field`.
    `Field` dimensions are treated as a scalar times the identify of
    the appropriate size. If all factors have dimension `Field` the
    dimension of the product is `Field`.
    """
    factors = tuple(factors)
    if not factors:
        raise ValueError("A SymbolicNode.MATMUL must contain at least one factor.")

    non_field_dimensions = [
        dims for node in factors if type(dims := node.dims) is not Field
    ]
    if not non_field_dimensions:
        dims = Field()
    else:
        dims = non_field_dimensions[0]
        try:
            for d in non_field_dimensions[1:]:
                dims = dims @ d
        except TypeError as err:
            raise ValueError(
                f"A SymbolicNode.MATMUL must have factors with compatible dimensions."
                f" The following dimensions are incompatible: {err}"
            )

    return SymbolicNode(
        stype=STYPE,
        dims=dims,
        args=ARGS_TYPE(factors),
        metadata=metadata,
    )


def product(
    *factors: SymbolicNode,
    metadata: dict | None = None,
):
    """
    Perform a MATMUL product of factors.

    Any factors that are already MATMUL nodes are flattened, so
    that calling `product(a, b)` does not increase the depth of
    the symbolic tree if either `a` or `b` are already MATMUL
    nodes.

    Parameters
    ----------
    factors: SymbolicNode
       The nodes that make up the matrix multiplication product.
    metadata: dict or None
       The metadata for the node.

    Note
    ----
    There must be at least one factor so that the dimensions of
    the product can be determined. The dimensions of the factors must
    be compatible.

    Dimensions are compatible if the input and output dimensions of
    adjacent factors are the same, or if the dimension is `Field`.
    `Field` dimensions are treated as a scalar times the identify of
    the appropriate size. If all factors have dimension `Field` the
    dimension of the product is `Field`.
    """
    flattened = ()
    for f in factors:
        if f.stype == STYPE:
            flattened += f.args
        else:
            flattened += (f,)

    return from_factors(flattened, metadata=metadata)
