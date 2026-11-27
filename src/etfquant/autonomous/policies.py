"""Long-only five-minute rules and daily/monthly research controls."""
from dataclasses import dataclass

import numpy as np

CANDIDATES = {
    "ma": [(8, 32, 1, 3), (12, 48, 2, 3), (24, 120, 3, 2), (12, 48, 3, 3)],
    "rsi": [(14, 27, 56, 1, 3), (24, 30, 60, 2, 3), (48, 35, 60, 2, 2), (24, 30, 60, 3, 3)],
    "bands": [(24, 2., "mean", 1, 3), (48, 1.75, "mean", 2, 3),
              (24, 2., "breakout", 1, 3), (48, 1.75, "breakout", 2, 2),
              (48, 1.75, "breakout", 3, 2)],
    "macd": [(12, 26, 9, 1, 3), (24, 52, 18, 2, 3), (36, 96, 24, 3, 2),
             (24, 52, 18, 3, 3)],
}


@dataclass(frozen=True)
class Decision:
    target: object = None
    action: str = "hold"
    reason: str = ""
    refresh: bool = False


class Technical:
    def __init__(self, market, model, params, cooldown):
        self.model, self.params, self.cooldown = model, tuple(params), cooldown
        self.last_change = -10_000
        self.active = np.zeros(len(market.codes), dtype=bool)
        self.confirm, self.count = self.params[-2:]
        close = market.signal_mark
        if model == "ma":
            a, b, _, _ = params
            score = market.ma(a) / market.ma(b) - 1
            self.entry, self.exit, self.score = score > .0005, score < -.0002, score
        elif model == "macd":
            a, b, c, _, _ = params
            dif, dea = market.macd(a, b, c)
            hist = (dif - dea) / close
            self.entry = (hist > .00003) & (dif > 0)
            self.exit = hist < -.00002
            self.score = hist + .2 * dif / close
        elif model == "rsi":
            n, lower, upper, _, _ = params
            score = market.rsi(n)
            prior = np.vstack((np.full_like(score[:1], np.nan), score[:-1]))
            recent = market.apply(lambda s: s.rolling(8, min_periods=3).min(), score)
            self.entry = (recent < lower) & (score > prior) & (score < lower + 12.)
            self.exit, self.score = score >= upper, lower + 12. - score
        else:
            n, width, variant, _, _ = params
            z = (close - market.ma(n)) / np.maximum(market.std(n), 1e-9)
            if variant == "mean":
                prior = np.vstack((np.full_like(z[:1], np.nan), z[:-1]))
                recent = market.apply(lambda s: s.rolling(8, min_periods=3).min(), z)
                self.entry = (recent < -width) & (z > prior) & (z < -.55)
                self.exit, self.score = z >= .05, -z
            else:
                self.entry, self.exit, self.score = z > width, z < -.1, z

    def choose(self, env):
        i = env.i - 1
        if i < self.confirm - 1:
            return Decision(reason="indicator_warmup")
        live = env.market.age[i] <= 12
        stop = env.cost_basis > 0
        value = env.holdings * env.market.mark_before[env.i]
        stop &= value < .975 * env.cost_basis
        exit_ = self.active & (self.exit[i] | stop | ~env.eligible)
        if not exit_.any() and env.i - self.last_change < self.cooldown:
            return Decision(reason="signal_cooldown")
        eligible = live & env.eligible & ~self.active & np.isfinite(self.score[i])
        entry = self.entry[i-self.confirm+1:i+1].all(axis=0) & eligible
        proposed = self.active & ~exit_
        capacity = max(0, self.count - int(proposed.sum()))
        if capacity:
            ranked = np.flatnonzero(entry)
            ranked = ranked[np.argsort(-self.score[i, ranked], kind="stable")]
            proposed[ranked[:capacity]] = True
        if np.array_equal(self.active, proposed):
            return Decision()
        self.active = proposed
        self.last_change = env.i
        w = proposed.astype(float) * min(env.cap, 1. / self.count)
        return Decision(w, "target", "technical_entry_exit_or_stop")


class Benchmark:
    def __init__(self, model):
        self.model = model
        self.last_period = None

    def choose(self, env):
        if self.model == "cash" or env.i % 48:
            return Decision()
        day, market = env.day.date, env.market
        period = day.to_period("M")
        if self.last_period == period or (self.model == "etf" and self.last_period is not None):
            return Decision()
        self.last_period = period
        weights = np.zeros(len(market.codes))
        if self.model == "etf":
            weights[market.lookup["510300"]] = 1.
        else:
            daily = market.inputs.daily
            idx = daily.market.sessions.get_loc(day)
            asof = daily.market.sessions[idx - 1]
            if self.model == "equal":
                close = daily.close.loc[asof]
                volume = daily.market.fields["volume"].loc[asof]
                mask = (close.notna() & volume.gt(0) & daily.age.loc[asof].ge(daily.universe.min_age) &
                        daily.adv.loc[asof].ge(daily.universe.min_amount))
                selected = [market.lookup[c] for c in market.codes if mask.get(c, False)
                            and env.eligible[market.lookup[c]]]
                if selected:
                    weights[selected] = 1. / len(selected)
            else:
                code = {"dual": "04", "minvar": "05", "hrp": "08"}[self.model]
                value = daily.preview(code, "E", asof, day)
                weights[:] = value.reindex(market.codes, fill_value=0.).to_numpy()
        return Decision(weights, "target", "monthly_prior_close_control", True)


class NetworkPolicy:
    def __init__(self, predict, stride):
        self.predict, self.stride = predict, stride

    def choose(self, env):
        if env.i % self.stride:
            return Decision(reason="ppo_decision_stride")
        if env.i <= 48:
            return Decision(reason="ppo_price_history_warmup")
        action = int(self.predict(env.observation()))
        return Decision(env.allocation(action), f"action_{action}", "frozen_ppo")
