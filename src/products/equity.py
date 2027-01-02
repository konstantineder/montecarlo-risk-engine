from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from products.product import Product


class Equity(Product):
    """Equity underlying; its value is the model spot at the observation date."""

    def __init__(self, asset_id: str | None = None):
        super().__init__(asset_ids=[asset_id])

    def build_underlying_graph(self, builder: "ProductGraphBuilder", phase: Phase,
                               observation_date: float) -> NodeHandle:
        return builder.spot(phase, self.get_asset_id(), observation_date)
