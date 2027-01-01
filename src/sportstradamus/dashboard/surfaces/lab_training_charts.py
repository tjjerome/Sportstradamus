"""Chart builder for the Lab Training run-at-a-glance strip."""

import plotly.graph_objects as go

_FUNNEL_STAGES = ("Trained", "G1 pass", "All gates (ship)", "Graduated live")
# Sizes (px): a stage's bar with its gap, and the room above and under the stages. The chart has
# no title and no axis, so plotly's default room for them stood empty; above, it keeps the
# height of plotly's hover toolbar, which otherwise sits on the first bar.
_STAGE_PX = 36
_TOP_PX = 32
_BOTTOM_PX = 16


def lifecycle_funnel(*, trained: int, g1_pass: int, all_gates: int, graduated: int) -> go.Figure:
    """Horizontal funnel of the four lifecycle stage counts, rendered as given.

    The four counts come from different formulas (row count; the six-gate system's
    ``g1_pass``/``ship`` columns; ``classify_lifecycle``'s older proxy for
    ``lifecycle_state``), so a real slate is not guaranteed to shrink monotonically
    stage over stage — this builder does not clamp, sort, or otherwise enforce it.
    """
    fig = go.Figure(go.Funnel(y=list(_FUNNEL_STAGES), x=[trained, g1_pass, all_gates, graduated]))
    fig.update_layout(
        height=len(_FUNNEL_STAGES) * _STAGE_PX + _TOP_PX + _BOTTOM_PX,
        margin={"t": _TOP_PX, "b": _BOTTOM_PX},
    )
    return fig
