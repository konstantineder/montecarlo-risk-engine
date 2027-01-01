from products.product import *
from maths.maths import compute_degree_of_truth
from request_interface.request_types import AtomicRequestType, AtomicRequest
import numpy as np
from typing import Optional, Sequence

class BarrierOptionType(Enum):
    DOWNANDOUT = "Down-And-Out"
    UPANDOUT = "Up-And-Out"
    DOWNANDIN = "Down-And-In"
    UPANDIN = "Up-And-In"     

# Barrier Option implementation
# Supports both single barrier and double barrier options
class BarrierOption(Product):
    graph_supported = True

    def __init__(
        self, 
        startdate                  : float, # Startdate of the contract           
        maturity                   : float, # Maturity of the option
        strike                     : float, # Strike price
        num_observation_timepoints : int,   # Number of observation timepoints used to check if barrier has been crossed
        option_type                : OptionType, # Set up type of option
        barrier1                   : float,      # first barrier
        barrier_option_type1       : Optional[BarrierOptionType], # Type of first barrier
        barrier2                   : Optional[float] = None,      # Second barrier (none if single barrier option)
        barrier_option_type2       : Optional[BarrierOptionType] = None, # Type of second barrier
        asset_id                   : str | None = None,
    ): 
        
        super().__init__(
            asset_ids=[asset_id],
            product_family=ProductFamily.BARRIER_PATH_TERMINAL,
        )
        self.strike = torch.tensor([strike], dtype=FLOAT,device=device)
        self.maturity=torch.tensor([maturity], dtype=FLOAT,device=device)
        self.product_timeline=torch.tensor([maturity], dtype=FLOAT,device=device)
        self.modeling_timeline=torch.linspace(startdate, maturity,num_observation_timepoints, dtype=FLOAT,device=device)
        self.regression_timeline=torch.tensor([], dtype=FLOAT,device=device)
        self.barrier1 = torch.tensor([barrier1], dtype=FLOAT,device=device)
        self.barrier_option_type1 = barrier_option_type1
        
        self.barrier2 = barrier2
        if barrier2 is not None:
            self.barrier2 = torch.tensor([barrier2], dtype=FLOAT,device=device) 
        self.barrier_option_type2 = barrier_option_type2

        self.option_type = option_type
        self.use_brownian_bridge = False
        self.use_seed = 12345
        self.rng = np.random.default_rng(12345)

        self.numeraire_requests = {
            idx: AtomicRequest(AtomicRequestType.NUMERAIRE, t)
            for idx, t in enumerate(self.modeling_timeline)
        }
        asset_id = self.get_asset_id()
        self.spot_requests = {
            (idx, asset_id): AtomicRequest(AtomicRequestType.SPOT)
            for idx in range(len(self.modeling_timeline))
        }
    
    def set_use_brownian_bridge(self):
        self.use_brownian_bridge = True

    @staticmethod
    def _compute_payoff_without_brownian_bridge_from_payload(
        paths: torch.Tensor,
        strike: torch.Tensor,
        option_type: OptionType,
        barrier1: torch.Tensor,
        barrier_option_type1: BarrierOptionType,
        barrier2: torch.Tensor | None = None,
        barrier_option_type2: BarrierOptionType | None = None,
    ) -> torch.Tensor:
        spots_at_maturity = paths[:,-1]
        max_spot = torch.max(paths, dim=1).values
        min_spot = torch.min(paths, dim=1).values

        is_max_below_barrier = compute_degree_of_truth(barrier1 - max_spot)
        is_min_above_barrier = compute_degree_of_truth(min_spot - barrier1)

        zero = torch.tensor([0.0], device=device)

        payoff = torch.zeros_like(spots_at_maturity)

        if barrier_option_type1 == BarrierOptionType.UPANDOUT:
            payoff = (
                torch.maximum(spots_at_maturity - strike, zero) * is_max_below_barrier
                if option_type == OptionType.CALL
                else torch.maximum(strike - spots_at_maturity, zero) * is_max_below_barrier
            )
        if barrier_option_type1 == BarrierOptionType.DOWNANDOUT:
            payoff = (
                torch.maximum(spots_at_maturity - strike, zero) * is_min_above_barrier
                if option_type == OptionType.CALL
                else torch.maximum(strike - spots_at_maturity, zero) * is_min_above_barrier
            )
        if barrier_option_type1 == BarrierOptionType.UPANDIN:
            payoff = (
                torch.maximum(spots_at_maturity - strike, zero) * (1 - is_max_below_barrier)
                if option_type == OptionType.CALL
                else torch.maximum(strike - spots_at_maturity, zero) * (1 - is_max_below_barrier)
            )
        if barrier_option_type1 == BarrierOptionType.DOWNANDIN:
            payoff = (
                torch.maximum(spots_at_maturity - strike, zero) * (1 - is_min_above_barrier)
                if option_type == OptionType.CALL
                else torch.maximum(strike - spots_at_maturity, zero) * (1 - is_min_above_barrier)
            )
        
        if barrier2 is not None and barrier_option_type2 is not None:

            is_max_below_barrier2 = compute_degree_of_truth(barrier2 - max_spot)
            is_min_above_barrier2 = compute_degree_of_truth(min_spot - barrier2)

            if barrier_option_type2 == BarrierOptionType.UPANDOUT:
                payoff *= is_max_below_barrier2
            elif barrier_option_type2 == BarrierOptionType.DOWNANDOUT:
                payoff *= is_min_above_barrier2
            elif barrier_option_type2 == BarrierOptionType.UPANDIN:
                payoff *= (1 - is_max_below_barrier2)
            elif barrier_option_type2 == BarrierOptionType.DOWNANDIN:
                payoff *= (1 - is_min_above_barrier2)

        return payoff

    def compute_payoff_without_brownian_bridge(self, paths, model):
        return BarrierOption._compute_payoff_without_brownian_bridge_from_payload(
            paths=paths,
            strike=self.strike,
            option_type=self.option_type,
            barrier1=self.barrier1,
            barrier_option_type1=self.barrier_option_type1,
            barrier2=self.barrier2,
            barrier_option_type2=self.barrier_option_type2,
        )
        
    @staticmethod
    def _compute_payoff_with_brownian_bridge_from_payload(
        spots: torch.Tensor,
        model,
        maturity: torch.Tensor,
        strike: torch.Tensor,
        option_type: OptionType,
        barrier1: torch.Tensor,
        barrier_option_type1: BarrierOptionType,
        rng: np.random.Generator,
        barrier2: torch.Tensor | None = None,
        barrier_option_type2: BarrierOptionType | None = None,
    ) -> torch.Tensor:
        sigma = model.get_volatility()
        spots_at_maturity = spots[:,-1]
        max_spot = torch.max(spots, dim=1).values  # Max spot across each path
        min_spot = torch.min(spots, dim=1).values
        num_spots = spots.shape[1]

        # Precompute Brownian bridge crossing probabilities
        log_spot_barrier = torch.log(spots / barrier1)
        log_spot_barrier_next = torch.log(spots[:, 1:] / barrier1)
        bridge_probs = torch.exp(-2 * log_spot_barrier[:, :-1] * log_spot_barrier_next / (sigma **2 * (maturity / num_spots)))

        is_max_below_barrier = compute_degree_of_truth(barrier1 - max_spot)
        is_min_above_barrier = compute_degree_of_truth(min_spot - barrier1)

        zero=torch.tensor([0.0], device=device)

        vanilla_payoff = (
            torch.maximum(spots_at_maturity - strike, zero)
            if option_type == OptionType.CALL
            else torch.maximum(strike - spots_at_maturity, zero)
        )

        # One draw per interval (barrier 1)
        rdns = rng.uniform(0, 1, size=bridge_probs.shape)
        rdns = torch.tensor(rdns, dtype=bridge_probs.dtype, device=bridge_probs.device)
        hit_probs1 = compute_degree_of_truth(bridge_probs - rdns)
        hit_barrier1 = 1 - torch.prod(1 - hit_probs1, dim=1)

        if barrier_option_type1 == BarrierOptionType.UPANDOUT:
            payoff = vanilla_payoff * is_max_below_barrier * (1-hit_barrier1)

        elif barrier_option_type1 == BarrierOptionType.DOWNANDOUT:
            payoff = vanilla_payoff * is_min_above_barrier * (1-hit_barrier1)

        elif barrier_option_type1 == BarrierOptionType.UPANDIN:
            payoff = vanilla_payoff * (1-is_max_below_barrier)* hit_barrier1

        elif barrier_option_type1 == BarrierOptionType.DOWNANDIN:
            payoff = vanilla_payoff * (1-is_min_above_barrier)* hit_barrier1

        else:
            raise NotImplementedError(f"Barrier type {barrier_option_type1} not supported.")
        
        if barrier2 is not None and barrier_option_type2 is not None:
            log_spot_barrier2 = torch.log(spots / barrier2)
            log_spot_barrier2_next = torch.log(spots[:, 1:] / barrier2)
            bridge_probs2 = torch.exp(-2 * log_spot_barrier2[:, :-1] * log_spot_barrier2_next / (sigma**2 * (maturity / num_spots)))

            # One draw per interval (barrier 2)
            rdns2 = rng.uniform(0, 1, size=bridge_probs2.shape)
            rdns2 = torch.tensor(rdns2, dtype=bridge_probs2.dtype, device=bridge_probs2.device)
            hit_probs2 = compute_degree_of_truth(bridge_probs2 - rdns2)
            hit_barrier2 = 1 - torch.prod(1 - hit_probs2, dim=1)

            max_spot = torch.max(spots, dim=1).values
            min_spot = torch.min(spots, dim=1).values

            is_max_below_barrier2 = compute_degree_of_truth(barrier2 - max_spot)
            is_min_above_barrier2 = compute_degree_of_truth(min_spot - barrier2)

            if barrier_option_type2 == BarrierOptionType.UPANDOUT:
                payoff *= is_max_below_barrier2 * (1 - hit_barrier2)
            elif barrier_option_type2 == BarrierOptionType.DOWNANDOUT:
                payoff *= is_min_above_barrier2 * (1 - hit_barrier2)
            elif barrier_option_type2 == BarrierOptionType.UPANDIN:
                payoff *= (1 - is_max_below_barrier2) * hit_barrier2
            elif barrier_option_type2 == BarrierOptionType.DOWNANDIN:
                payoff *= (1 - is_min_above_barrier2) * hit_barrier2
            else:
                raise NotImplementedError(f"Barrier type {barrier_option_type2} not supported.")

        return payoff

    def compute_payoff_with_brownian_bridge(self, spots, model):
        return BarrierOption._compute_payoff_with_brownian_bridge_from_payload(
            spots=spots,
            model=model,
            maturity=self.maturity,
            strike=self.strike,
            option_type=self.option_type,
            barrier1=self.barrier1,
            barrier_option_type1=self.barrier_option_type1,
            rng=self.rng,
            barrier2=self.barrier2,
            barrier_option_type2=self.barrier_option_type2,
        )

            
    def payoff(self, spots, model):
            if self.use_brownian_bridge==True:
                return self.compute_payoff_with_brownian_bridge(spots, model)
            else:
                return self.compute_payoff_without_brownian_bridge(spots, model)

    def compute_pv_analytically(self, model):
            S=model.get_spot()
            rate=model.get_rate()
            sigma=model.get_volatility()

            B=self.barrier1
            K=self.strike
            T=self.maturity
            sqrtT = torch.sqrt(T)

            norm = torch.distributions.Normal(0.0, 1.0)

            if self.barrier_option_type1==BarrierOptionType.UPANDOUT:
                if self.option_type == OptionType.CALL:

                    d1_spot_strike = (torch.log(S/ K) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d1_spot_barrier = (torch.log(S / B) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d1_barrier_strike = (torch.log(B**2 / (K*S)) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d1_barrier_spot = (torch.log(B / S) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d2_spot_strike = d1_spot_strike - sigma * sqrtT
                    d2_spot_barrier = d1_spot_barrier - sigma * sqrtT
                    d2_barrier_strike = d1_barrier_strike - sigma * sqrtT
                    d2_barrier_spot = d1_barrier_spot - sigma * sqrtT

                    is_spot_below_barrier=S < B

                    term1=norm.cdf(d1_spot_strike)-norm.cdf(d1_spot_barrier)
                    term2=norm.cdf(d1_barrier_strike)-norm.cdf(d1_barrier_spot)
                    term3=norm.cdf(d2_spot_strike)-norm.cdf(d2_spot_barrier)
                    term4=norm.cdf(d2_barrier_strike)-norm.cdf(d2_barrier_spot)

                    term_spot=S * (term1-(B/S)**(1+2*rate/(sigma**2))*term2)
                    term_strike=K * torch.exp(-rate * T) * (term3-(S/B)**(1-2*rate/(sigma**2))*term4)

                    return is_spot_below_barrier*(term_spot-term_strike)
                    
                else:
                    return NotImplementedError(f"Analytical method for up-and-out {self.option_type} not yet implemented")
            
            elif self.barrier_option_type1 == BarrierOptionType.DOWNANDOUT:
                if self.option_type == OptionType.CALL:
                    
                    d1 = (torch.log(S/ K) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d2 = d1 - sigma * sqrtT
                    d1_barrier_strike = (torch.log(B**2 / (K*S)) + (rate + 0.5 * sigma**2) * T) / (sigma * sqrtT)
                    d2_barrier_strike = d1_barrier_strike - sigma * sqrtT

                    factor = (B/S)**(2*rate/sigma**2)

                    term1 = S * norm.cdf(d1) - K * torch.exp(-rate * T) * norm.cdf(d2)
                    term2 = (B/S) * norm.cdf(d1_barrier_strike) - (K/S) * torch.exp(-rate * T) * norm.cdf(d2_barrier_strike)

                    is_above_barrier = S > B
                    return is_above_barrier * (term1 - S * factor * term2)
            
            else:
                return NotImplementedError(f"Analytical method for {self.barrier_option_type1} not yet implemented")

    
    def get_graph_event_requests(self, event_index):
        return (
            [request.handle for request in self.spot_requests.values()]
            + [self.numeraire_requests[len(self.product_timeline) - 1].handle],
            [],
        )

    def build_payoff_graph(self, builder, trade_index, phase, values):
        from graph.nodes import BarrierPayoffNode, BrownianBridgePayoffNode
        if self.use_brownian_bridge:
            dependencies = (values, builder.tensor(self.maturity), builder.tensor(self.strike),
                            builder.tensor(self.barrier1), builder.inputs.random_stream(self.rng))
            node = BrownianBridgePayoffNode
        else:
            dependencies = (values, builder.tensor(self.strike), builder.tensor(self.barrier1))
            node = BarrierPayoffNode
        if self.barrier2 is not None:
            dependencies += (builder.tensor(self.barrier2),)
        return builder.register(node(
            phase, dependencies, self.option_type, self.barrier_option_type1, self.barrier_option_type2,
        ))

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        return builder.build_terminal_event(
            trade_index, phase, state,
            [self.spot_requests[(index, self.get_asset_id())] for index in range(len(self.modeling_timeline))],
            self.numeraire_requests[len(self.product_timeline) - 1], stack=True
        )

    def compute_normalized_cashflows(self, time_idx, model, resolved_requests, regression_RegressionFunction=None, state=None):
        monitored_paths = torch.stack(
            [
                resolved_requests[0][self.spot_requests[(idx, self.get_asset_id())].handle]
                for idx in range(len(self.modeling_timeline))
            ],
            dim=1,
        )
        numeraire = resolved_requests[0][self.numeraire_requests[len(self.product_timeline)-1].handle]
        normalized = self.payoff(monitored_paths, model) / numeraire
        return state, normalized.unsqueeze(1)
