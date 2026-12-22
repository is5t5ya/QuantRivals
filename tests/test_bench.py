"""仅用合成日线和内存账户验证每日研究评估器。"""
from copy import deepcopy
import json
import unittest

from test_validation import series, quote, C
from agent import bench, frontier, planner, validation


def bars(n, rate=.003):
    return [dict(b, open=round(b["open"],2), high=b["close"]+.01,
                 low=b["close"]-.01) for b in series(n, rate)]


def portfolio(qty=0):
    return dict(total=100000, positions=[dict(code=C, qty=qty)] if qty else [])


class ProposalTests(unittest.TestCase):
    def test_ewma20_lag_half_life_and_budget(self):
        self.assertIn("ewma20", frontier.RULES)
        s = bars(190)
        day = s[-1]["date"]
        mass = sum(2 ** (-i/20) for i in range(160))
        # 唯一一次上涨 8%，分别放在 T、T-1、T-21、窗口首日及窗口外。
        for age in (-1, 0, 20, 159, 160):
            with self.subTest(age=age):
                for i, b in enumerate(reversed(s)):
                    price = 16.2 if i <= age+1 else 15
                    b.update(close=price, high=max(price,b["open"]), low=min(price,b["open"]))
                args = ({C:s}, {C:quote(C,s)}, portfolio(), day)
                item = bench.propose(*args, "ewma20")["items"][0]
                expected = 8 * (2 ** (-age/20) / mass) ** .5 if 0 <= age < 160 else 0
                self.assertEqual(item["end"], day)
                self.assertAlmostEqual(item["ewma_pct"], expected)
                self.assertGreater(item["score_bp"], 10)
                self.assertEqual(item["target"], int(20000 / max(1, expected) / 1620) * 100)
                self.assertEqual(item["score_bp"], planner.plan(*args)["items"][0]["score_bp"])

    def test_ewma20_keeps_original_risk_veto(self):
        s = bars(190)
        for i, b in enumerate(s[-21:]):
            price = 16 if i % 2 else 17
            b.update(close=price, high=max(price,b["open"]), low=min(price,b["open"]))
        item = bench.propose({C:s}, {C:quote(C,s)}, portfolio(100), s[-1]["date"], "ewma20")["items"][0]
        self.assertGreater(item["score_bp"], 10)
        self.assertGreater(item["volatility"], 4)
        self.assertEqual((item["target"], item["delta"]), (0, -100))
        self.assertIn("波动率", item["reason"])

    def test_vma50_uses_exact_trailing_window_and_strict_comparison(self):
        self.assertIn("vma50", frontier.RULES)
        s = bars(190)
        day = s[-1]["date"]
        for b in s[-50:]:
            b.update(close=17, high=max(b["open"],17), low=min(b["open"],17))
        # 第 51 根不应计入。开盘序列不变，使评分始终超过买入门槛。
        s[-51].update(close=18, high=18)
        for oldest, expected in ((17,0), (17.5,0), (16.5,1100)):
            s[-50].update(close=oldest, high=18)
            p = bench.propose({C:s}, {C:quote(C,s)}, portfolio(100), day, "vma50")
            item = p["items"][0]
            self.assertEqual(item["end"], day)
            self.assertGreater(item["score_bp"], 10)
            self.assertEqual(item["target"], expected)

    def test_vma50_above_average_still_obeys_volatility_limit(self):
        s = bars(190)
        for i, b in enumerate(s[-50:]):
            price = 17.5 if i % 2 else 16.5
            b.update(close=price, high=max(price,b["open"]), low=min(price,b["open"]))
        p = bench.propose({C:s}, {C:quote(C,s)}, portfolio(100), s[-1]["date"], "vma50")
        item = p["items"][0]
        self.assertGreater(item["score_bp"], 10)
        self.assertGreater(item["volatility"], 4)
        self.assertEqual(item["target"], 0)
        self.assertIn("波动率", item["reason"])

    def test_unknown_method_never_runs(self):
        for key in ("ridge", "unknown", None, []):
            with self.assertRaises(ValueError):
                bench.evaluate({}, "2026-12-11", key)
            with self.assertRaises(ValueError):
                bench.propose({}, {}, portfolio(), "2026-12-11", key)

    def test_buffer_retains_without_increasing_and_new_orders_need_ten_bp(self):
        for rate, held in ((.0005,100), (0,0)):
            s = bars(185, rate)
            day = s[-1]["date"]
            for qty, expected in ((100,held),(0,0)):
                p = bench.propose({C:s}, {C:quote(C,s)}, portfolio(qty), day, "buffer")
                self.assertEqual(p["items"][0]["target"], expected)
                self.assertEqual(p["items"][0]["delta"], expected-qty)

    def test_all_methods_ignore_post_cutoff_and_hold_if_inputs_are_incomplete(self):
        s = bars(190)
        day = s[-1]["date"]
        q = quote(C,s)
        future = s + [dict(s[-1], date="2099-01-01", open=0, close=0, volume=0)]
        for key in bench.METHODS:
            with self.subTest(method=key):
                p = bench.propose({C:s}, {C:q}, portfolio(), day, key)
                self.assertEqual(p, bench.propose({C:future}, {C:q}, portfolio(), day, key))
                self.assertEqual(p["version"], bench.BENCH_VERSION+"-"+key)
                self.assertGreater(p["items"][0]["target"], 0)
                for bad in ({}, {C:dict(q, asof=day+" 14:59:59")}, {C:dict(q, price=0)}):
                    entry = bench.propose({C:s}, bad, portfolio(100), day, key)["items"][0]
                    self.assertEqual((entry["score_bp"],entry["target"],entry["delta"]), (None,100,0))

    def test_volatility_and_trend_can_only_reduce_eligible_budget(self):
        s = bars(182)
        # 保持开盘收益正且相同。收盘单日波动约 2%，下跌日成交量更高。
        for i, bar in enumerate(s):
            if i % 2:
                bar.update(close=bar["open"]*.98, low=bar["open"]*.98, volume=100000)
        day = s[-1]["date"]
        args = ({C:s}, {C:quote(C,s)}, portfolio(), day)
        base = planner.plan(*args)["items"][0]
        reduced = bench.propose(*args,"vol_scale")["items"][0]
        blocked = bench.propose(*args,"trend")["items"][0]
        self.assertGreater(base["target"], reduced["target"])
        self.assertGreater(reduced["target"], 0)
        self.assertEqual(reduced["target"] % 100, 0)
        self.assertEqual(blocked["target"], 0)

    def test_cached_plan_matches_reference_models(self):
        s = bars(190, None)
        data = {code:s for code in planner.POOL}
        account = portfolio(100)
        old = deepcopy((data,account))
        cache = {}
        for i in (182, 183, 190):
            hist = {code:s[:i] for code in planner.POOL}
            quotes = {code:quote(code,s[:i]) for code in planner.POOL}
            day = s[i-1]["date"]
            signals = bench._signals(data,quotes,day,cache)
            for key, original in (("ridge",planner.plan), ("shrink",validation.challenger_plan)):
                a = bench._plan(signals,account,day,key)
                b = original(hist,quotes,account,day)
                for item, reference in zip(a["items"],b["items"]):
                    for field in ("score_bp", "target", "days", "volatility", "drivers"):
                        self.assertEqual(item[field],reference[field])
            ensemble = bench.propose(data,quotes,account,day,"ensemble")["items"][0]
            self.assertEqual(ensemble["score_bp"],planner.score(s[:i],weight=.5)["score_bp"])
        self.assertEqual(old,(data,account))


class EvaluationTests(unittest.TestCase):
    def test_ewma20_costs_and_future_isolation(self):
        s = bars(bench.MIN_BARS + bench.PERIOD)
        for i, b in enumerate(s):
            if i % 2:
                b.update(close=b["open"]*.98, low=b["open"]*.98)
        day = s[-1]["date"]
        result = bench.evaluate({C:s}, day, "ewma20")
        future = dict(s[-1], date="2099-01-01", open=1, close=1, high=1, low=1)
        self.assertEqual(result, bench.evaluate({C:s+[future]}, day, "ewma20"))
        stats = result["windows"][0]["strategies"]
        candidate = stats["candidate"]
        self.assertGreater(candidate["fees"], 0)
        self.assertAlmostEqual(candidate["fees"], candidate["turnover_pct"] * .5, delta=.15)
        self.assertLess(candidate["turnover_pct"], stats["ridge"]["turnover_pct"])
        control = bench.evaluate({C:s}, day, "vol_scale")["windows"][0]["strategies"]
        for key in ("ridge", "shrink", "equal"):
            self.assertEqual(stats[key], control[key])

    def test_vma50_replay_charges_fees_and_ignores_future_shock(self):
        s = bars(bench.MIN_BARS + bench.PERIOD)
        day = s[-1]["date"]
        result = bench.evaluate({C:s}, day, "vma50")
        future = dict(s[-1], date="2099-01-01", open=1, close=1, low=1, high=1)
        self.assertEqual(result, bench.evaluate({C:s+[future]}, day, "vma50"))
        stats = result["windows"][0]["strategies"]
        # 单调上涨时过滤器始终放行，逐笔费用和净收益应与原模型一致。
        self.assertGreater(stats["candidate"]["fees"], 0)
        self.assertEqual(stats["candidate"], stats["ridge"])

    def test_eligibility_checks_multiple_windows_and_activity(self):
        def window(candidate, drawdown=2, trades=1):
            return dict(strategies=dict(candidate=dict(return_pct=candidate, max_drawdown_pct=drawdown,
                                                      trades=trades),
                                        ridge=dict(return_pct=1, max_drawdown_pct=2),
                                        equal=dict(return_pct=3)))
        yes = [window(4),window(2),window(0)]
        self.assertEqual(bench._compare(yes),dict(wins=2,equal_wins=1,mean_excess_pct=1,eligible=True))
        for case in (yes[:2], [window(4),window(1),window(1)], [window(2),window(2),window(-5)],
                     [window(4,3)]*3, [window(4,trades=0)]*3, []):
            self.assertFalse(bench._compare(case)["eligible"])

    def test_nonoverlapping_replays_and_turnover(self):
        s = bars(425)
        day = s[-2]["date"]
        r = bench.evaluate({C:s}, day, "buffer")
        json.dumps(r, allow_nan=False)
        windows = r["windows"]
        self.assertEqual(len(windows), 4)
        self.assertEqual((windows[0]["start"],windows[-1]["end"]), (s[-242]["date"],day))
        for prev, nxt in zip(windows,windows[1:]):
            self.assertEqual(prev["end"],nxt["start"])
        for w in windows:
            self.assertEqual(w["days"],60)
            self.assertEqual(set(w["strategies"]),{"candidate","equal","ridge","shrink"})
            stats = w["strategies"]["candidate"]
            self.assertGreater(stats["trades"],0)
            self.assertGreater(stats["fees"],0)
            self.assertAlmostEqual(stats["turnover_pct"]*100000/100*.0005,stats["fees"],delta=.15)
        self.assertFalse(r["eligible"])
        early = bench.evaluate({C:s},s[240]["date"],"buffer")
        self.assertEqual(early["windows"],[])
        self.assertIsNone(early["mean_excess_pct"])
        self.assertFalse(early["eligible"])
