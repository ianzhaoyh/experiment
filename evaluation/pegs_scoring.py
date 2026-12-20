"""Shared PEGS evaluator for the full framework, ablations and HexaShell."""

import math


SCORING_VERSION = "stable_insertion_within_budget_v1"
STABLE_STEPS = 30


class StableInsertion:
    def __init__(self, step_budget):
        self.step_budget = step_budget
        self.streak = 0
        self.step = None

    def observe(self, step, passes):
        if self.step is None and 0 < step <= self.step_budget:
            self.streak = self.streak + 1 if passes else 0
            if self.streak == STABLE_STEPS:
                self.step = step


def scored_station(base, budget, connector=None):
    if connector is not None:
        from mjfit_connectors import info

        spec = info(connector)
        yaw_limit = float(spec["phase_tolerance_deg"])
        penetration_limit = float(spec["clearance_mm"]) / 1000

    class ScoredStation(base):
        def reset(self, *args, **kwargs):
            self.pegs_score = StableInsertion(budget)
            result = super().reset(*args, **kwargs)
            self.pegs_score = StableInsertion(budget)
            return result

        def tick(self):
            previous = self.steps
            super().tick()
            if self.steps == previous or self.pegs_score.step is not None:
                return
            passes = self.grasp_step is not None and self.passed()
            if passes and connector is not None:
                _, tip_z, _ = self.tip_metrics()
                yaw = self.yaw_error_deg()
                penetration = self.penetration_m()
                passes = (all(map(math.isfinite, (tip_z, yaw, penetration))) and tip_z <= 0
                          and abs(yaw) <= yaw_limit and penetration <= penetration_limit)
            self.pegs_score.observe(self.steps, bool(passes))

        def truth(self, hold=True, limit_steps=None):
            score = self.pegs_score
            if hold and score.step is None and score.streak:
                stop = budget if limit_steps is None else min(budget, limit_steps)
                for _ in range(STABLE_STEPS - score.streak):
                    if self.steps >= stop or score.step is not None:
                        break
                    self.tick()
            result = super().truth(hold=False, limit_steps=limit_steps)
            return {**result, "pegs_scoring": SCORING_VERSION, "pegs_success_step": score.step,
                    "pegs_success": score.step is not None}

    return ScoredStation
