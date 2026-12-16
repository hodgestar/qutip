"""
A node that stores a sum over other symbolic nodes.
"""

from __future__ import annotations

import typing

from qutip.core.dimensions import Field

from .core import SymbolicArgsType, SymbolicNode, SymbolicType

if typing.TYPE_CHECKING:
    from collections.abc import Iterable

STYPE = SymbolicType.SUM.value
ARGS_TYPE = SymbolicArgsType.SUM


def from_terms(
    terms: Iterable[SymbolicNode],
    *,
    metadata: dict | None = None,
):
    """
    Construct a SUM node from terms.

    Parameters
    ----------
    terms: Iterable[SymbolicNode]
       The nodes that make up the sum.
    metadata: dict or None
       The metadata for the node.

    Note
    ----
    There must be at least one term so that the dimensions of
    the sum can be determined. The dimensions of the terms must
    be compatible.

    Dimensions are compatible if they are the same or the dimension
    is `Field`. `Field` dimensions are treated as a scalar times
    the identify of the appropriate size. If all terms have dimension
    `Field` the dimension of the sum is `Field`.
    """
    terms = tuple(terms)
    if not terms:
        raise ValueError("A SymbolicNode.SUM must contain at least one term.")
    non_field_dimensions = {
        dims: None for node in terms if type(dims := node.dims) is not Field
    }
    if not non_field_dimensions:
        dims = Field()
    elif len(non_field_dimensions) == 1:
        dims = tuple(non_field_dimensions)[0]
    else:
        display_dims = ", ".join(str(d) for d in non_field_dimensions)
        raise TypeError(
            f"A SymbolicNode.SUM must have terms with compatible dimensions."
            f" The following dimensions are incompatible: {display_dims}"
        )
    return SymbolicNode(
        stype=STYPE,
        dims=dims,
        args=ARGS_TYPE(terms),
        metadata=metadata,
    )


def sum(
    *terms: SymbolicNode,
    metadata: dict | None = None,
):
    """
    Perform a SUM of terms.

    Any terms that are already SUM nodes are flattened, so
    that calling `sum(a, b)` does not increase the depth of
    the symbolic tree if either `a` or `b` are already SUM
    nodes.

    Parameters
    ----------
    terms: SymbolicNode
       The nodes that make up the sum.
    metadata: dict or None
       The metadata for the node.

    Note
    ----
    There must be at least one term so that the dimensions of
    the sum can be determined. The dimensions of the terms must
    be compatible.

    Dimensions are compatible if they are the same or the dimension
    is `Field`. `Field` dimensions are treated as a scalar times
    the identify of the appropriate size. If all terms have dimension
    `Field` the dimension of the sum is `Field`.
    """
    flattened = ()
    for t in terms:
        if t.stype == STYPE:
            flattened += t.args
        else:
            flattened += (t,)

    return from_terms(flattened, metadata=metadata)
