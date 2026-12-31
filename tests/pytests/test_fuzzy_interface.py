from context import *

from math import log

import pytest
import torch

from fuzzy_interface import (
    FuzzyConfig, FuzzyInterface, FuzzyMode, FuzzyOperation, FuzzyPhase, FuzzyRequest,
)
from maths.maths import FuzzyLogicSmoothingType, fuzzy_max, fuzzy_min
from products.product import Product


def register(*requests, config=FuzzyConfig()):
    product = Product()
    product.fuzzy_requests.update(enumerate(requests))
    interface = FuzzyInterface(config, higher_derivatives=True)
    interface.collect_and_index_requests([product])
    interface.start_calibration()
    return interface


def test_independent_handles_and_lifecycle():
    a, b = Product(), Product()
    a.fuzzy_requests[0] = FuzzyRequest(FuzzyOperation.MAX)
    b.fuzzy_requests[0] = FuzzyRequest(FuzzyOperation.MAX)
    first = FuzzyInterface(FuzzyConfig(), higher_derivatives=True)
    first.collect_and_index_requests([a, b])
    assert [a.fuzzy_requests[0].handle, b.fuzzy_requests[0].handle] == [0, 1]
    x = torch.arange(1., 6.)
    with pytest.raises(RuntimeError, match="REGISTERING"):
        first.max(x, handle=0)
    first.start_calibration()
    with pytest.raises(RuntimeError, match="closed"):
        first.collect_and_index_requests([a])
    for bad_handle in [None, -1, 2, True, 0.0]:
        with pytest.raises(ValueError, match="handle"):
            first.max(x, handle=bad_handle)
    with pytest.raises(ValueError, match="MIN"):
        first.min(x, handle=0)
    first.max(2 * x, handle=1)
    with pytest.raises(RuntimeError, match="Uncalibrated"):
        first.freeze()
    first.max(x, handle=0)
    first.freeze()
    assert first.epsilons == pytest.approx((1.8, 3.6))
    torch.testing.assert_close(first.max(x, handle=1), fuzzy_max(x, eps=3.6))
    first.close()
    assert first.phase is FuzzyPhase.CLOSED
    with pytest.raises(RuntimeError, match="CLOSED"):
        first.max(x, handle=0)

    second = FuzzyInterface(FuzzyConfig(), higher_derivatives=True)
    second.collect_and_index_requests([b, a])
    first.close()  # An old interface cannot unbind requests from a later run.
    assert [a.fuzzy_requests[0].handle, b.fuzzy_requests[0].handle] == [1, 0]
    assert second.needs_calibration
    second.close()


def test_local_modes_sigmoid_and_masked_calibration(monkeypatch):
    sigmoid = FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH
    interface = register(
        FuzzyRequest(FuzzyOperation.MAX, mode=FuzzyMode.HARD),
        FuzzyRequest(FuzzyOperation.MIN, sigmoid, fixed_parameter=2.5),
        FuzzyRequest(FuzzyOperation.INDICATOR, sigmoid, quantile=0.5, max_width=1.5),
        config=FuzzyConfig(report_main_coverage=True),
    )
    x = torch.tensor([-1., 2., 4., float("nan")], dtype=torch.float64)
    active = torch.tensor([True, True, True, False])
    interface.indicator(x, active=active, handle=2)
    interface.freeze()
    assert interface.epsilons == (None, 2.5, log(99) / 1.5)
    assert interface.diagnostics[1].width == pytest.approx(log(99) / 2.5)
    node = interface.diagnostics[2]
    assert (node.num_active_paths, node.raw_width, node.width) == (3, 2., 1.5)
    assert node.clipped and node.coverage == pytest.approx(1/3)
    monkeypatch.setattr(torch, "quantile", lambda *args: pytest.fail("Recalibrated during pricing"))
    y = torch.tensor([-1.5, 0., 1.5, 2.], dtype=torch.float64)
    torch.testing.assert_close(interface.max(y, 1., handle=0), y.clamp_min(1.))
    torch.testing.assert_close(interface.min(y, handle=1), fuzzy_min(y, eps=2.5, smoothing_type=sigmoid))
    assert interface.diagnostics[1].main_coverage == 0.75
    assert interface.indicator(y, handle=2)[:3].tolist() == pytest.approx([0.01, 0.5, 0.99])
    assert interface.diagnostics[2].main_coverage == 0.75


@pytest.mark.parametrize("kwargs", [
    {"quantile": 0.}, {"quantile": 1.}, {"quantile": float("nan")},
    {"fallback_width": 0.}, {"max_width": float("inf")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        FuzzyConfig(**kwargs)


@pytest.mark.parametrize("x", [torch.zeros(3), torch.empty(0)])
def test_degenerate_sample_requires_explicit_fallback(x):
    interface = register(FuzzyRequest(FuzzyOperation.MAX))
    with pytest.raises(ValueError, match="positive smoothing width"):
        interface.max(x, handle=0)
    assert interface.needs_calibration
    fallback = register(FuzzyRequest(FuzzyOperation.MAX), config=FuzzyConfig(fallback_width=0.5))
    fallback.max(x, handle=0)
    assert fallback.epsilons[0] == 0.5
    assert fallback.diagnostics[0].used_fallback


def test_do_not_pool_states_or_hide_invalid_samples():
    interface = register(FuzzyRequest(FuzzyOperation.MIN), config=FuzzyConfig(fallback_width=0.5))
    with pytest.raises(ValueError, match="one value per path"):
        interface.min(torch.ones(8, 2), handle=0)
    with pytest.raises(ValueError, match="Non-finite"):
        interface.min(torch.tensor([float("inf")]), handle=0)
    with pytest.raises(ValueError, match="boolean mask"):
        interface.min(torch.ones(3), handle=0, active=torch.ones(3))
    interface.min(5., torch.tensor([[2.], [1.]]), handle=0)
    assert interface.epsilons[0] == pytest.approx(3.2)
