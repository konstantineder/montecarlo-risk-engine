"""Immutable timeline information shared by the graph and legacy controller."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class RegressionStep:
    date: float
    next_event: int
    exercise_index: int | None
    exposure_index: int | None


@dataclass(frozen=True)
class TradeTimeline:
    event_dates: tuple[float, ...]
    modeling_indices: tuple[int, ...]
    exposure_event_ends: tuple[int, ...]
    regression_steps: tuple[RegressionStep, ...]

    @classmethod
    def from_product(cls, product, simulation_indices, exposure_dates):
        events = tuple(product.product_timeline.tolist())
        exercise = {date: idx for idx, date in enumerate(product.regression_timeline.tolist())}
        exposure = {date: idx for idx, date in enumerate(exposure_dates)}
        steps = []
        for date in sorted(exercise.keys() | exposure.keys(), reverse=True):
            i = bisect_left(events, date)
            if i == len(events):
                continue
            next_event = i + int(events[i] == date)
            steps.append(RegressionStep(date, next_event, exercise.get(date), exposure.get(date)))
        return cls(
            events,
            tuple(simulation_indices[date] for date in product.modeling_timeline.tolist()),
            tuple(bisect_right(events, date) for date in exposure_dates),
            tuple(steps),
        )


@dataclass(frozen=True)
class ExecutionPlan:
    simulation_dates: tuple[float, ...]
    exposure_dates: tuple[float, ...]
    reporting_dates: tuple[float, ...]
    reporting_indices: tuple[int, ...]
    delayed_indices: tuple[tuple[int, ...], ...]
    trades: tuple[TradeTimeline, ...]

    @classmethod
    def from_controller(cls, controller):
        simulation_dates = tuple(controller.simulation_timeline.tolist())
        exposure_dates = tuple(controller.exposure_timeline.tolist())
        simulation_indices = {date: index for index, date in enumerate(simulation_dates)}
        return cls(
            simulation_dates,
            exposure_dates,
            tuple(controller.metric_exposure_timeline.tolist()),
            tuple(controller.metric_exposure_indices.tolist()),
            tuple(tuple(indices.tolist()) for indices in controller.netting_set_delayed_exposure_indices),
            tuple(TradeTimeline.from_product(product, simulation_indices, exposure_dates)
                  for product in controller.products),
        )
