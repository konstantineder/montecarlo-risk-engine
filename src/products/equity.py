from products.product import Product


class Equity(Product):
    """Equity underlying; its value is the model spot at the observation date."""

    def __init__(self, asset_id: str | None = None):
        super().__init__(asset_ids=[asset_id])

    def build_underlying_graph(self, builder, phase, observation_date):
        return builder.spot(phase, self.get_asset_id(), observation_date)
