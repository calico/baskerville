import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from baskerville import viz


def test_plot_logo_pair_shared_ylim_and_validation():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.5, size=(12, 4))
    b = rng.normal(0.0, 2.0, size=(12, 4))
    fig, (ax_a, ax_b) = viz.plot_logo_pair(
        a, b, labels=("Ref", "Alt"), variant_offset=5, title="demo"
    )
    try:
        assert ax_a.get_ylim() == ax_b.get_ylim()
        assert ax_a.get_ylabel() == "Ref"
        assert ax_b.get_ylabel() == "Alt"
        assert any(line.get_xdata()[0] == 5 for line in ax_a.lines)
    finally:
        plt.close(fig)

    # Stacked positive and negative rows must not be clipped.
    pos = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    neg = np.array([[-1.0, -1.0, -1.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
    fig_stack, (ax_pos, ax_neg) = viz.plot_logo_pair(pos, neg)
    try:
        lo, hi = ax_pos.get_ylim()
        assert ax_neg.get_ylim() == (lo, hi)
        assert hi >= 4.0
        assert lo <= -4.0
    finally:
        plt.close(fig_stack)

    with pytest.raises(ValueError):
        viz.plot_logo_pair(np.zeros((10, 4)), np.zeros((12, 4)))
    with pytest.raises(ValueError):
        viz.plot_logo_pair(np.zeros((10, 3)), np.zeros((10, 3)))
