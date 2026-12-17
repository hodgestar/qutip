"""
Support for converting a symbolic tree to a JAX callable.
"""

import numbers

import jax
import jax.numpy as jnp

from ..nodes import SymbolicNode
from .core import stypedispatch

jax.config.update("jax_enable_x64", True)


@stypedispatch
def to_jax(node: SymbolicNode):
    raise TypeError(f"SymbolicNode with stype={node.stype!r} not supported by to_jax.")


_from_node = to_jax.from_node


@to_jax.register("qobj")
def _from_qobj(node: SymbolicNode):
    jxa = jnp.array(node.args.data.to_array(), dtype=jnp.complex128)
    return jxa


@to_jax.register("adjoint")
def _from_adjoint(node: SymbolicNode):
    return _from_node(node.args.value).T.conj()


@to_jax.register("conjugate")
def _from_conjugate(node: SymbolicNode):
    return _from_node(node.args.value).conj()


@to_jax.register("constant")
def _from_constant(node: SymbolicNode):
    return node.args.value


@to_jax.register("negate")
def _from_negate(node: SymbolicNode):
    return -_from_node(node.args[0])


@to_jax.register("matmul")
def _from_matmul(node: SymbolicNode):
    assert node.args, "SymbolicNode.MATMUL has empty tuple of factors"
    jxa = _from_node(node.args[0])
    for n in node.args[1:]:
        jxa_n = _from_node(n)
        if isinstance(jxa, numbers.Complex) or isinstance(jxa_n, numbers.Complex):
            jxa = jxa * jxa_n
        else:
            jxa = jxa @ jxa_n
    return jxa


@to_jax.register("negate")
def _from_negate(node: SymbolicNode):
    return -_from_node(node.args.value)


@to_jax.register("sum")
def _from_sum(node: SymbolicNode):
    assert node.args, "SymbolicNode.SUM has empty tuple of terms"
    jxa = _from_node(node.args[0])
    for n in node.args[1:]:
        jxa = jxa + _from_node(n)
    return jxa


@to_jax.register("tensor")
def _from_tensor(node: SymbolicNode):
    assert node.args, "SymbolicNode.TENSOR has empty tuple of subspaces"
    jxa = _from_node(node.args[0])
    for n in node.args[1:]:
        jxa = jnp.kron(jxa, _from_node(n))
    return jxa


@to_jax.register("transpose")
def _from_transpose(node: SymbolicNode):
    return _from_node(node.args.value).T
