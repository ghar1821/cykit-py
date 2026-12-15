"""A gate has one name, which is also its column in ``obs``.

The name starts with ``gate_``. The prefix is added when a gate is made, and
after that the full name is used everywhere. Gates in files written by older
versions have no prefix. They keep the names they have.
"""

import numpy as np
import pytest

import cykit

X, Y = "CD3 (FITC-A)", "CD19 (PE-A)"
BOX = [[500.0, -200.0], [500.0, 2000.0], [20000.0, 2000.0], [20000.0, -200.0]]
SMALL = [[500.0, -200.0], [500.0, 300.0], [5000.0, 300.0], [5000.0, -200.0]]


def _add_drawn_gate(adata, name, *, box=BOX, parent=None):
    """Add a gate with an outline, the way the plotting window does."""
    columns = [cykit.find_channel_name(adata, c) for c in (X, Y)]
    mask = cykit.polygon_mask(np.asarray(adata.X[:, columns], dtype=float), np.asarray(box))
    meta = {"x": X, "y": Y, "layer": "X", "vertices": [box], "shape_types": ["polygon"]}
    return cykit.add_gate(adata, name, mask, parent=parent, meta=meta)


def _make_old_style(adata):
    """Rename the gates as cykit did before gate names started with ``gate_``."""
    gates = adata.uns["cykit"]["gates"]
    old = {name: name.removeprefix("gate_") for name in gates}
    adata.obs.rename(columns=old, inplace=True)
    adata.uns["cykit"]["gates"] = {
        old[name]: {**record, "parent": old.get(record["parent"], "")}
        for name, record in gates.items()
    }


@pytest.fixture
def gated(demo):
    """A gate called "gate_cells" with "gate_small" nested inside it."""
    _add_drawn_gate(demo, "cells")
    _add_drawn_gate(demo, "small", box=SMALL, parent="gate_cells")
    return demo


# ------------------------------------------------------------------ making gates
def test_a_new_gate_gets_the_prefix_in_its_name_and_its_column(gated):
    assert "gate_cells" in gated.obs and "cells" not in gated.obs
    assert cykit.gate_order(gated) == ["gate_cells", "gate_small"]
    assert cykit.gate_children(gated, "gate_cells") == ["gate_small"]


def test_the_prefix_is_not_added_twice(demo):
    everything = np.ones(demo.n_obs, dtype=bool)
    cykit.add_gate(demo, "cells", everything)
    cykit.add_gate(demo, "gate_cells", ~everything)  # the same gate, replaced
    assert cykit.gate_order(demo) == ["gate_cells"]
    assert not demo.obs["gate_cells"].any()


def test_a_gate_named_like_another_column_leaves_that_column_alone(demo):
    before = demo.obs["sample"].copy()
    cykit.add_gate(demo, "sample", np.ones(demo.n_obs, dtype=bool))
    assert demo.obs["sample"].equals(before)
    assert demo.obs["gate_sample"].all()


# ------------------------------------------------------------------- using gates
@pytest.mark.parametrize("prefix", ["gate_", ""], ids=["prefixed", "old file"])
def test_every_function_takes_the_name_that_is_in_obs(gated, tmp_path, prefix):
    if not prefix:
        _make_old_style(gated)
    cells, small = f"{prefix}cells", f"{prefix}small"
    n_cells, n_small = int(gated.obs[cells].sum()), int(gated.obs[small].sum())
    assert 0 < n_small < n_cells < gated.n_obs

    stats = cykit.gate_stats(gated, small, parent=cells)
    assert stats["gate"] == small and stats["n"] == n_small
    assert stats["pct_parent"] == pytest.approx(100 * n_small / n_cells)
    assert cykit.gate_mask(gated, small).sum() == n_small
    assert cykit.subset_controls({"a": gated}, cells)["a"].n_obs == n_cells
    ax = cykit.plot_biaxial(gated, X, Y, layer="X", subset=cells, color_by=small)
    assert f"{n_cells:,} events" in ax.get_title(loc="left")
    cykit.plot_gate(gated, small)
    cykit.gating_pdf(gated, tmp_path / "gates.pdf")


def test_changing_an_old_gate_keeps_its_name(gated):
    _make_old_style(gated)
    _add_drawn_gate(gated, "cells", box=SMALL)
    assert cykit.recompute_gates(gated, "cells") == ["small"]
    assert cykit.gate_order(gated) == ["cells", "small"]
    assert not [c for c in gated.obs if c.startswith("gate_")]


@pytest.mark.parametrize(
    "call",
    [
        lambda a: cykit.subset_controls({"a": a}, "cells"),
        lambda a: cykit.subset_controls({"a": a}, "cells", required=False),
        lambda a: cykit.gate_stats(a, "cells"),
        lambda a: cykit.gate_stats(a, "gate_small", parent="cells"),
        lambda a: cykit.gate_mask(a, "cells"),
        lambda a: cykit.gate_record(a, "cells"),
        lambda a: cykit.plot_gate(a, "cells"),
        lambda a: cykit.plot_biaxial(a, X, Y, layer="X", subset="cells"),
        lambda a: cykit.plot_biaxial(a, X, Y, layer="X", color_by="cells"),
        lambda a: cykit.add_gate(a, "new", np.ones(a.n_obs, dtype=bool), parent="cells"),
    ],
)
def test_leaving_out_the_prefix_is_an_error_that_gives_the_right_name(gated, call):
    with pytest.raises(KeyError, match="did you mean 'gate_cells'"):
        call(gated)


@pytest.mark.parametrize("which", ["positive_gate", "negative_gate"])
def test_the_spillover_matrix_does_not_ignore_a_name_without_the_prefix(controls, which):
    """It would split the events automatically and give a different matrix."""
    stained, unstained = controls
    for control in stained.values():
        cykit.add_gate(control, "mine", np.arange(control.n_obs) < 1000)
    with pytest.raises(KeyError, match="did you mean 'gate_mine'"):
        cykit.compute_spillover_matrix(stained, unstained=unstained, **{which: "mine"})


def test_a_true_false_column_that_is_not_a_gate_still_works(demo):
    demo.obs["live"] = np.arange(demo.n_obs) < 1000
    assert cykit.subset_controls({"a": demo}, "live")["a"].n_obs == 1000
    assert cykit.add_gate(demo, "g", np.ones(demo.n_obs, dtype=bool), parent="live").sum() == 1000
