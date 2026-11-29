"""Axis ordering for the application's MDA editor."""
from itertools import permutations

from superqt.utils import signals_blocked


class PositionAxisOrderMixin:
    def _update_available_axis_orders(self):
        # Upstream forces p before c, leaving Positions + Channels with only
        # one choice. Permit channel-first position traversal in our editor.
        axes = self.tab_wdg.usedAxes()
        previous = self.axis_order.currentText()
        orders = []
        for order in permutations(axes):
            if any(
                first in order and second in order
                and order.index(first) > order.index(second)
                for first, second in (("t", "z"), ("p", "g"), ("p", "z"), ("g", "z"))
            ):
                continue
            orders.append("".join(order))
        retained = "".join(axis for axis in previous if axis in axes)
        selected = next(
            (order for order in orders
             if "".join(axis for axis in order if axis in retained) == retained),
            orders[0] if orders else "",
        )
        with signals_blocked(self.axis_order):
            self.axis_order.clear()
            self.axis_order.addItems(orders)
            self.axis_order.setCurrentText(selected)
            self.axis_order.setEnabled(len(orders) > 1 and not getattr(self, "_locked", False))
        self.valueChanged.emit()
