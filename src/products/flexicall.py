from products.european_option import *

class FlexiCall(Product):
    """
    Implementation of FlexiCall for a basket of European options
    Payoff depends on specification of the underlyings of options
    Current product classes supported: Equity, Bond and Swap
    """

    def __init__(
        self, 
        underlyings        : list[EuropeanOption], 
        num_exercise_rights: int, 
        asset_id           : str | None = None,
    ):
        
        super().__init__(
            asset_ids=[asset_id],
            product_family=ProductFamily.FLEXICALL_EXERCISE,
        )
        assert num_exercise_rights <= len(underlyings), \
            "Number of exercise rights cannot exceed number of underlyings"
        assert all(
            opt.option_type == underlyings[0].option_type 
            for opt in underlyings
            ), "All underlyings must have the same option type"
        
        self.underlyings = sorted(underlyings, key=lambda opt: opt.exercise_date.item())
        assert all(
            self.underlyings[i].exercise_date < self.underlyings[i+1].exercise_date 
            for i in range(len(underlyings)-1)
            ), "Exercise dates must be distinct"
        
        exercise_dates = [opt.exercise_date.item() for opt in self.underlyings]
        self.product_timeline = torch.tensor(exercise_dates, dtype=FLOAT, device=device)
        self.modeling_timeline = self.product_timeline
        self.regression_timeline = self.product_timeline
        self.num_exercise_rights = num_exercise_rights

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        return builder.build_discrete_exercise_event(
            self, phase, event_index, state, coefficients, self.underlyings[event_index].strike,
            self.underlyings[0].option_type, underlying=self.underlyings[event_index].underlying,
            compare_exercised_continuation=True,
        )

    def get_num_states(self):
        return self.num_exercise_rights + 1
    
    def get_initial_state(self):
        return self.num_exercise_rights
