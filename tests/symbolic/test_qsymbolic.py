"""
Tests for qutip.symbolic.qsymbolic.
"""

import pytest

import qutip
from qutip.symbolic.nodes import (
    adjoint,
    conjugate,
    matmul,
    negate,
    sum,
    tensor,
    to_node,
    transpose,
)
from qutip.symbolic.qsymbolic import Qsymbolic

# Helpful constants

qobj_2x3 = qutip.Qobj([[1, 2, 3], [4, 5, 6]])
qobj_3x2 = qutip.Qobj([[1, 2], [3, 4], [5, 6]])
sx = qutip.sigmax()
sy = qutip.sigmay()


class TestQsymbolic:
    def test_create_empty(self):
        H = Qsymbolic()
        assert H._node is None

    def test_create_from_node(self):
        H = Qsymbolic(node := to_node(5))
        assert H._node is node

    def test_dims(self):
        H = Qsymbolic(to_node(5))
        assert H.dims == [1]

    @pytest.mark.parametrize(
        ("value", "expected_type"),
        [
            pytest.param(5, "scalar", id="constant"),
            pytest.param(qutip.sigmax(), "oper", id="oper"),
        ],
    )
    def test_type_constant(self, value, expected_type):
        H = Qsymbolic(to_node(value))
        assert H.type == expected_type

    @pytest.mark.parametrize(
        ("value", "expected_superrep"),
        [
            pytest.param(5, None, id="constant"),
            pytest.param(qutip.sigmax(), None, id="oper"),
            pytest.param(qutip.spre(qutip.sigmax()), "super", id="oper"),
        ],
    )
    def test_superrep(self, value, expected_superrep):
        H = Qsymbolic(to_node(value))
        assert H.superrep == expected_superrep

    def test_data(self):
        H = Qsymbolic()
        with pytest.raises(TypeError) as err:
            _ = H.data
        assert str(err.value) == (
            "QSymbolic does not support direct conversion to data."
            " Use `qutip.symbolic.visitors.to_qobj(...)` to obtain a `Qobj`"
            " and then access `.data` on it instead."
        )

    def test_dtype(self):
        H = Qsymbolic()
        with pytest.raises(TypeError) as err:
            _ = H.dtype
        assert str(err.value) == "QSymbolic does not have a dtype."

    def test_to(self):
        H = Qsymbolic()
        with pytest.raises(TypeError) as err:
            H.to("dense")
        assert str(err.value) == "QSymbolic does not have a dtype to alter."

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(5, 1, id="constant-constant"),
            pytest.param(qutip.sigmax(), qutip.sigmay(), id="oper-oper"),
            pytest.param(qutip.sigmax(), 2, id="oper-constant"),
            pytest.param(2, qutip.sigmax(), id="constant-oper"),
            pytest.param(qutip.spre(qutip.sigmax()), 3, id="super-constant"),
            pytest.param(3, qutip.spre(qutip.sigmax()), id="constant-super"),
        ],
    )
    def test_add(self, left, right):
        left_node = to_node(left)
        right_node = to_node(right)
        H = Qsymbolic(left_node) + right
        assert H._node == sum.from_terms((left_node, right_node))

    def test_add_with_no_node(self):
        H = Qsymbolic() + 1
        assert H._node == to_node(1)

    def test_add_with_zero(self):
        H = Qsymbolic()
        H_plus_0 = H + 0
        assert H is H_plus_0

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(5, 1, id="constant-constant"),
            pytest.param(qutip.sigmax(), qutip.sigmay(), id="oper-oper"),
            pytest.param(qutip.sigmax(), 2, id="oper-constant"),
            pytest.param(2, qutip.sigmax(), id="constant-oper"),
            pytest.param(qutip.spre(qutip.sigmax()), 3, id="super-constant"),
            pytest.param(3, qutip.spre(qutip.sigmax()), id="constant-super"),
        ],
    )
    def test_radd(self, left, right):
        left_node = to_node(left)
        right_node = to_node(right)
        H = left + Qsymbolic(right_node)
        assert H._node == sum.from_terms((left_node, right_node))

    def test_radd_with_no_node(self):
        H = 1 + Qsymbolic()
        assert H._node == to_node(1)

    def test_radd_with_zero(self):
        H = Qsymbolic()
        H_plus_0 = 0 + H
        assert H is H_plus_0

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(5, 1, id="constant-constant"),
            pytest.param(qutip.sigmax(), qutip.sigmay(), id="oper-oper"),
            pytest.param(qutip.sigmax(), 2, id="oper-constant"),
            pytest.param(2, qutip.sigmax(), id="constant-oper"),
            pytest.param(qutip.spre(qutip.sigmax()), 3, id="super-constant"),
            pytest.param(3, qutip.spre(qutip.sigmax()), id="constant-super"),
        ],
    )
    def test_sub(self, left, right):
        left_node = to_node(left)
        right_node = to_node(right)
        H = Qsymbolic(left_node) - right
        assert H._node == sum.from_terms((left_node, negate.negate(right_node)))

    def test_sub_with_no_node(self):
        H = Qsymbolic() - 1
        assert H._node == negate.negate(to_node(1))

    def test_sub_with_zero(self):
        H = Qsymbolic()
        H_minus_0 = H - 0
        assert H is H_minus_0

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(5, 1, id="constant-constant"),
            pytest.param(qutip.sigmax(), qutip.sigmay(), id="oper-oper"),
            pytest.param(qutip.sigmax(), 2, id="oper-constant"),
            pytest.param(2, qutip.sigmax(), id="constant-oper"),
            pytest.param(qutip.spre(qutip.sigmax()), 3, id="super-constant"),
            pytest.param(3, qutip.spre(qutip.sigmax()), id="constant-super"),
        ],
    )
    def test_rsub(self, left, right):
        left_node = to_node(left)
        right_node = to_node(right)
        H = left - Qsymbolic(right_node)
        assert H._node == sum.from_terms((left_node, negate.negate(right_node)))

    def test_rsub_with_no_node(self):
        H = 1 - Qsymbolic()
        assert H._node == to_node(1)

    def test_rsub_with_zero(self):
        H = Qsymbolic(to_node(5))
        minus_H = 0 - H
        assert minus_H._node == negate.negate(to_node(5))

    def test_rsub_with_zero_and_no_node(self):
        H = Qsymbolic()
        minus_H = 0 - H
        assert H is minus_H

    @pytest.mark.parametrize(
        ("values"),
        [
            pytest.param((5, 3), id="field-field"),
            pytest.param((5, 3, 2), id="field-field-field"),
            pytest.param((sx, 4), id="oper-field"),
            pytest.param((3, sx), id="field-oper"),
        ],
    )
    def test_mul(self, values):
        nodes = [to_node(v) for v in values]
        H = Qsymbolic(nodes[0])
        for v in values[1:]:
            H = H * v
        assert H._node == matmul.from_factors(nodes)

    def test_mul_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            Qsymbolic() * 5
        assert str(err.value) == "An empty Qsymbolic does not support multiplication."

    def test_mul_with_non_fields_raises(self):
        with pytest.raises(TypeError) as err:
            Qsymbolic(to_node(sy)) * sx
        assert str(err.value) == (
            "Qsymbolic __mul__ (*) requires at least one of the operands to be a scalar."
        )

    @pytest.mark.parametrize(
        ("values"),
        [
            pytest.param((5, 3), id="field-field"),
            pytest.param((5, 3, 2), id="field-field-field"),
            pytest.param((sx, 4), id="oper-field"),
            pytest.param((3, sx), id="field-oper"),
        ],
    )
    def test_rmul(self, values):
        nodes = [to_node(v) for v in values]
        H = Qsymbolic(nodes[-1])
        for v in reversed(values[:-1]):
            H = v * H
        assert H._node == matmul.from_factors(nodes)

    def test_rmul_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            5 * Qsymbolic()
        assert str(err.value) == "An empty Qsymbolic does not support multiplication."

    def test_rmul_with_non_fields_raises(self):
        with pytest.raises(TypeError) as err:
            sx * Qsymbolic(to_node(sy))
        assert str(err.value) == (
            "Qsymbolic __rmul__ (*) requires at least one of the operands to be a scalar."
        )

    @pytest.mark.parametrize(
        ("values"),
        [
            pytest.param((sx, sy), id="oper-oper"),
            pytest.param((sx, sy, sx), id="oper-oper-oper"),
            pytest.param((5, 3), id="field-field"),
            pytest.param((5, 3, 2), id="field-field-field"),
            pytest.param((sx, 4), id="oper-field"),
            pytest.param((3, sx), id="field-oper"),
            pytest.param((qobj_2x3, qobj_3x2), id="oper-oper-non-square"),
        ],
    )
    def test_matmul(self, values):
        nodes = [to_node(v) for v in values]
        H = Qsymbolic(nodes[0])
        for v in values[1:]:
            H = H @ v
        assert H._node == matmul.from_factors(nodes)

    def test_matmul_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            Qsymbolic() @ sx
        assert str(err.value) == "An empty Qsymbolic does not support multiplication."

    @pytest.mark.parametrize(
        ("values"),
        [
            pytest.param((sx, sy), id="oper-oper"),
            pytest.param((sx, sy, sx), id="oper-oper-oper"),
            pytest.param((5, 3), id="field-field"),
            pytest.param((5, 3, 2), id="field-field-field"),
            pytest.param((sx, 4), id="oper-field"),
            pytest.param((3, sx), id="field-oper"),
            pytest.param((qobj_2x3, qobj_3x2), id="oper-oper-non-square"),
        ],
    )
    def test_rmatmul(self, values):
        nodes = [to_node(v) for v in values]
        H = Qsymbolic(nodes[-1])
        for v in reversed(values[:-1]):
            H = v @ H
        assert H._node == matmul.from_factors(nodes)

    def test_rmatmul_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            sx @ Qsymbolic()
        assert str(err.value) == "An empty Qsymbolic does not support multiplication."

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(qutip.sigmax(), qutip.sigmay(), id="oper-oper"),
        ],
    )
    def test_tensor(self, left, right):
        left_node = to_node(left)
        right_node = to_node(right)
        H = Qsymbolic(left_node) & right
        assert H._node == tensor.from_subspaces((left_node, right_node))

    @pytest.mark.parametrize(
        ("left", "right", "fields"),
        [
            pytest.param(5, 1, "[0, 1]", id="constant-constant"),
            pytest.param(qutip.sigmax(), 2, "[1]", id="oper-constant"),
            pytest.param(2, qutip.sigmax(), "[0]", id="constant-oper"),
            pytest.param(qutip.spre(qutip.sigmax()), 3, "[1]", id="super-constant"),
            pytest.param(3, qutip.spre(qutip.sigmax()), "[0]", id="constant-super"),
        ],
    )
    def test_tensor_with_fields_raises(self, left, right, fields):
        left_node = to_node(left)
        with pytest.raises(TypeError) as err:
            Qsymbolic(left_node) & right
        assert str(err.value) == (
            "A SymbolicNode.TENSOR must not have subspaces with field dimensions."
            f" The following dimensions are fields: {fields}"
        )

    def test_tensor_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            Qsymbolic() & qutip.sigmax()
        assert str(err.value) == (
            "An empty Qsymbolic does not support tensor products."
        )

    @pytest.mark.parametrize(
        ("values"),
        [
            pytest.param((5, 3), id="field-field"),
            pytest.param((5, 3, 2), id="field-field-field"),
            pytest.param((sx, 4), id="oper-field"),
        ],
    )
    def test_truediv(self, values):
        left_node = to_node(values[0])
        H = Qsymbolic(left_node)
        for v in values[1:]:
            H = H / v
        assert H._node == matmul.from_factors(
            (left_node,) + tuple(to_node(1 / v) for v in values[1:])
        )

    def test_truediv_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError) as err:
            Qsymbolic(to_node(sy)) / 0
        assert str(err.value) == "division by zero"

    def test_truediv_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            Qsymbolic() / 5
        assert str(err.value) == "An empty Qsymbolic does not support multiplication."

    def test_truediv_with_non_field_raises(self):
        with pytest.raises(TypeError) as err:
            Qsymbolic(to_node(sy)) / sx
        assert str(err.value) == (
            "unsupported operand type(s) for /: 'Qsymbolic' and 'Qobj'"
        )

    @pytest.mark.parametrize(
        ("value",),
        [
            pytest.param(5, id="constant"),
            pytest.param(qutip.sigmax(), id="oper"),
            pytest.param(qutip.spre(qutip.sigmax()), id="super"),
        ],
    )
    def test_neg(self, value):
        node = to_node(value)
        H = -Qsymbolic(node)
        assert H._node == negate.negate(node)

    def test_neg_with_no_node(self):
        H = Qsymbolic()
        assert H is -H

    @pytest.mark.parametrize(
        ("a_value", "b_value", "expected_result"),
        [
            pytest.param(None, None, True, id="none-none-eq"),
            pytest.param(5, 5, True, id="constant-constant-eq"),
            pytest.param(1, 5, False, id="constant-constant-neq"),
            pytest.param(5, None, False, id="constant-none-neq"),
            pytest.param(None, 5, False, id="none-constant-neq"),
            pytest.param(qutip.sigmax(), qutip.sigmax(), True, id="oper-oper-eq"),
            pytest.param(qutip.sigmax(), qutip.sigmay(), False, id="oper-oper-neq"),
        ],
    )
    def test_equality(self, a_value, b_value, expected_result):
        a = Qsymbolic(to_node(a_value)) if a_value is not None else Qsymbolic()
        b = Qsymbolic(to_node(b_value)) if b_value is not None else Qsymbolic()
        result = a == b
        assert result is expected_result

    @pytest.mark.parametrize(
        ("op", "n"),
        [
            pytest.param(sx, 1, id="oper-one"),
            pytest.param(sx, 2, id="oper-two"),
            pytest.param(sx, 3, id="oper-three"),
        ],
    )
    @pytest.mark.xfail(raises=TypeError, strict=True, reason="not yet implemented")
    def test_pow(self, op, n):
        H = Qsymbolic(to_node(op))
        H**n

    def test_pow_with_empty_symbolic_raises(self):
        with pytest.raises(ValueError) as err:
            Qsymbolic() ** 2
        assert (
            str(err.value) == "An empty Qsymbolic does not support raising to a power."
        )

    @pytest.mark.parametrize(
        ("op", "n", "m"),
        [
            pytest.param(sx, 0.5, None, id="oper-fraction"),
            pytest.param(sx, -1, None, id="oper-negative-int"),
            pytest.param(sx, 2, 3, id="oper-m-not-none"),
            pytest.param(qobj_3x2, 2, None, id="non-square-oper"),
        ],
    )
    def test_pow_only_supports_non_negative_integer_n(self, op, n, m):
        H = Qsymbolic(to_node(op))
        with pytest.raises(TypeError) as err:
            pow(H, n, m)

        if m is None:
            err_msg = f"'Qsymbolic' and {type(n).__name__!r}"
        else:
            err_msg = f"'Qsymbolic', {type(n).__name__!r}, {type(m).__name__!r}"

        assert (
            str(err.value) == f"unsupported operand type(s) for ** or pow(): {err_msg}"
        )

    @pytest.mark.parametrize(
        ("value",),
        [
            pytest.param(5, id="constant"),
            pytest.param(qutip.sigmax(), id="oper"),
            pytest.param(qutip.spre(qutip.sigmax()), id="super"),
        ],
    )
    def test_dag(self, value):
        node = to_node(value)
        H = Qsymbolic(node).dag()
        assert H._node == adjoint.adjoint(node)

    def test_dag_with_no_node(self):
        H = Qsymbolic()
        assert H is H.dag()

    @pytest.mark.parametrize(
        ("value",),
        [
            pytest.param(5, id="constant"),
            pytest.param(qutip.sigmax(), id="oper"),
            pytest.param(qutip.spre(qutip.sigmax()), id="super"),
        ],
    )
    def test_conj(self, value):
        node = to_node(value)
        H = Qsymbolic(node).conj()
        assert H._node == conjugate.conjugate(node)

    def test_conj_with_no_node(self):
        H = Qsymbolic()
        assert H is H.conj()

    @pytest.mark.parametrize(
        ("value",),
        [
            pytest.param(5, id="constant"),
            pytest.param(qutip.sigmax(), id="oper"),
            pytest.param(qutip.spre(qutip.sigmax()), id="super"),
        ],
    )
    def test_trans(self, value):
        node = to_node(value)
        H = Qsymbolic(node).trans()
        assert H._node == transpose.transpose(node)

    def test_trans_with_no_node(self):
        H = Qsymbolic()
        assert H is H.trans()
