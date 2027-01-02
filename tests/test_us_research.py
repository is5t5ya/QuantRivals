"""截断重算、风险预算、历史隔离及模拟账本恢复。"""
from copy import deepcopy
from datetime import datetime, timedelta
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from agent import planner, us_research as model, us_forward as live
from core import us_book as ledger
from core.files import load
from markets.us_symbols import ISSUERS, SYMBOLS, POOL
from us_service import USDesk
from us_fixture import prices, evidence, quotes, BEFORE, OPEN, DAY, NEXT


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = prices()

    def test_same_as_production_preceding_160_known_labels(self):
        t=338
        scores=model.signals(self.raw,t,{})
        for k in POOL:
            prefix=self.raw[k][:t+1]
            self.assertEqual(planner.score(prefix)["score_bp"],scores[k]["score"])
            self.assertEqual(planner.score(prefix,weight=.25)["score_bp"],scores[k]["shrink"])
        changed={k:v[:t+1] + [dict(open=1.,close=900)] for k,v in self.raw.items()}
        self.assertEqual(model.signals(changed,t,{}),scores)
        self.assertRaises(ValueError,model.signals,self.raw,180,{})

    def test_prefix_audit_checks_real_signals_and_detects_future_access(self):
        report = model.replay_prefix_audit(self.raw, DAY)
        self.assertEqual(report["version"], model.PREFIX_AUDIT_VERSION)
        self.assertEqual(report["first_signal_day"], self.raw["SPY"][-241]["date"])
        self.assertEqual(report["last_signal_day"], self.raw["SPY"][-2]["date"])
        self.assertEqual(report["days"], 240)
        self.assertEqual(set(report["metrics"]), {"ridge", "buffer"})
        original = model.signals

        def leaking(series, t, cache):
            scores = original(series, t, cache)
            if t+1 < len(series["AAPL"]):
                scores["AAPL"]["score"] += series["AAPL"][t+1]["close"]
            return scores

        with patch.object(model, "signals", leaking):
            with self.assertRaisesRegex(ValueError, report["first_signal_day"] + " 截断重算信号"):
                model.replay_prefix_audit(self.raw, DAY)

    def test_prefix_audit_cross_window_buffer_fees_risk_and_order_mismatch(self):
        data = deepcopy(self.raw)
        rows = data["AAPL"]
        for row in rows:
            row.update(open=100, close=100, low=99, high=101)
        first = len(rows) - model.DAYS - 1

        def forecast(series, t, cache):
            score = {59:20, 60:5, 61:20}.get(t-first, 0)
            return {k:dict(score=score if k=="AAPL" else 0, mean=0, shrink=0,
                           sector=ISSUERS[k][1], vol=5 if t==first+61 else 2) for k in POOL}

        with patch.object(model, "signals", forecast):
            report = model.replay_prefix_audit(data, DAY)
            rows.append(dict(date=NEXT, open=999))
            self.assertEqual(report, model.replay_prefix_audit(data, DAY))
            rows[first+61]["open"] = 101
            changed = model.replay_prefix_audit(data, DAY)
            with patch.object(ledger, "orders", side_effect=[[], [], [dict(code="AAPL", side="buy", qty=1)]]):
                with self.assertRaisesRegex(ValueError, rows[first]["date"] + " ridge 截断重算委托"):
                    model.replay_prefix_audit(data, DAY)
        for method in ("ridge", "buffer"):
            activity = report["metrics"][method]["activity_windows"]
            self.assertEqual(activity[0], changed["metrics"][method]["activity_windows"][0])
            self.assertEqual((activity[0]["buy_fees_usd"], activity[1]["sell_fees_usd"]), (10, 10))
        # 首笔费用使缓冲预算只够 199 股，第 61 次开盘卖一股，波动超限后再清仓。
        self.assertEqual([p["ridge"] for p in report["curve"][59:62]], [-.01, -.02, -.02])
        self.assertEqual([p["buffer"] for p in report["curve"][59:62]], [-.01, -.01005, -.02])
        self.assertEqual(changed["curve"][60]["ridge"], .1799)
        self.assertEqual(changed["curve"][60]["buffer"], -.00905)

    def test_panel_enforces_dates_volume_split_and_drop_intraday(self):
        out=model.panel({k:v+[dict(date=NEXT)] for k,v in self.raw.items()},DAY)
        self.assertEqual(out,self.raw)
        for override in (dict(provisional=True),dict(date="2026-12-11"),dict(volume=0),dict(open=30000,high=30001)):
            data=deepcopy(self.raw)
            data["JPM"][-1].update(override)
            self.assertRaises(ValueError,model.panel,data,DAY)
        self.assertRaises(ValueError,model.panel,{},DAY)

    def test_bullish_evidence_cannot_admit_or_replace_failed_price_signals(self):
        scores={k:dict(score=90-i*3,sector=ISSUERS[k][1],vol=2.,trend=True) for i,k in enumerate(POOL)}
        px={k:100. for k in SYMBOLS}
        base,_=model.allocate("ridge",scores,ledger.new(),px)
        self.assertEqual(set(base),{"AAPL","MSFT","TSLA","JPM"})
        reviews={k:dict(factor=0 if k=="AAPL" else .5 if k=="MSFT" else 1.) for k in scores}
        sized,reasons=model.allocate("rivals",scores,ledger.new(),px,reviews)
        self.assertEqual(sized,{"MSFT":100,"TSLA":200,"JPM":200})
        self.assertIn("否决",reasons["AAPL"])
        self.assertIn("行业",reasons["NVDA"])
        self.assertIn("选满",reasons["JNJ"])
        scores["MSFT"]["vol"]=4.1
        scores["JPM"]["score"]=10
        selected,_=model.allocate("ridge",scores,ledger.new(),px)
        self.assertNotIn("JPM",selected)
        self.assertNotIn("MSFT",selected)

    def test_frozen_at_evidence_and_risk_disagreement(self):
        data=evidence()
        s=dict(code="AAPL",score=12.,vol=1.)
        def decide():
            return model.debate(s,data,BEFORE.isoformat())
        self.assertEqual(decide()["factor"],1)
        asset=data["assets"]["AAPL"]
        asset["finance"]["vote"]=-1
        self.assertEqual(decide()["factor"],0)
        asset["news"]["missing"]=True
        self.assertEqual(decide()["factor"],.5)
        asset["finance"]["missing"]=True
        self.assertEqual(decide()["factor"],.5)
        asset["news"]["items"][0]["published"]=OPEN.isoformat()
        self.assertRaises(ValueError,decide)
        asset["news"]["items"]=[]
        asset["finance"]["observed"]=OPEN.isoformat()
        self.assertRaises(ValueError,decide)

    def test_inverse_msfe_weights_are_per_stock_and_cumulative(self):
        series = {k:[dict(open=100)]*4 for k in ("AAPL", "JPM")}
        scores = {k:dict(mean=10, score=20, ensemble=15) for k in series}
        pending, losses = {}, {}
        model._msfe_scores(series, 0, scores, pending, losses)
        swapped = dict(scores, JPM=dict(mean=20, score=10, ensemble=15))
        model._msfe_scores(series, 1, swapped, pending, losses)
        result, weights = model._msfe_scores(series, 2, scores, pending, losses)
        self.assertEqual(weights, {"AAPL":.2, "JPM":.2})
        self.assertEqual(result["AAPL"]["score"], 12)
        _, weights = model._msfe_scores(series, 3, scores, pending, losses)
        self.assertEqual(weights, {"AAPL":.2, "JPM":.5})
        self.assertEqual(scores["AAPL"]["score"], 20)

    def test_inverse_msfe_waits_for_second_open_and_keeps_risk_exit(self):
        data = deepcopy(self.raw)
        rows = data["AAPL"]
        first = model.LENGTH - model.DAYS - 1
        for row in rows:
            row.update(open=100, close=100, low=99, high=101)

        def forecast(series, t, cache):
            active = first+59 <= t <= first+62
            return {k:dict(score=30 if active and k=="AAPL" else 0, mean=0, shrink=0,
                           ensemble=15 if active and k=="AAPL" else 0,
                           sector=ISSUERS[k][1], vol=5 if t==first+62 else 1) for k in POOL}

        with patch.object(model, "signals", forecast):
            report = model.replay_inverse_msfe(data, DAY)
            rows.append(dict(date=NEXT, open=999))
            self.assertEqual(report, model.replay_inverse_msfe(data, DAY))
            rows[first+61]["open"] = 100.30
            changed = model.replay_inverse_msfe(data, DAY)

        key = "us-inverse-msfe-v1"
        self.assertEqual(report["version"], key)
        self.assertEqual(set(report["metrics"]), {"ridge", "ensemble", key})
        self.assertNotIn(key, model.HISTORY | model.LIVE)
        self.assertEqual(report["first_signal_day"], rows[first]["date"])
        self.assertEqual(report["last_signal_day"], rows[-3]["date"])
        self.assertEqual(report["end"], DAY)
        base = report["metrics"][key]
        other = changed["metrics"][key]
        self.assertEqual(base["weights"][:61], other["weights"][:61])
        self.assertEqual(base["weights"][60]["ridge"]["AAPL"], .5)
        self.assertEqual(base["weights"][61]["ridge"]["AAPL"], 0)
        self.assertAlmostEqual(other["weights"][61]["ridge"]["AAPL"], 1)
        self.assertEqual(other["weights"][61]["signal_day"], rows[first+61]["date"])
        # 第60次开盘买200股，第61次减一股。误差改变最早影响第62次开盘。
        self.assertEqual(base["activity_windows"][0]["buy_fees_usd"], 10)
        self.assertEqual(base["activity_windows"][1]["sell_fees_usd"], 10)
        self.assertEqual(report["curve"][61][key], -.02)
        self.assertEqual(changed["curve"][61][key], changed["curve"][60][key])
        self.assertLess(changed["curve"][62][key], changed["curve"][61][key])
        self.assertEqual(other["position_costs"]["exit"]["amount_usd"], 19900)

    def test_trend_or_uses_twenty_changes_through_signal_close(self):
        rows = [dict(close=100, volume=100) for _ in range(23)]
        rows[0]["close"] = 90
        rows[22]["close"] = 120
        self.assertFalse(model._trend_or(rows, 21))
        rows[20].update(close=102, volume=50)
        rows[21]["close"] = 101
        self.assertTrue(model._trend_or(rows, 21))  # 只有动量为正
        rows[21]["close"] = 100
        rows[20]["volume"] = 101
        self.assertTrue(model._trend_or(rows, 21))  # 只有量差为正
        rows[20]["volume"] = 100
        self.assertFalse(model._trend_or(rows, 21))

    def test_trend_or_cross_window_fees_risk_and_cutoff(self):
        data = deepcopy(self.raw)
        rows = data["AAPL"]
        first = len(rows) - model.DAYS - 1
        for row in rows:
            row.update(open=100, close=100, low=99, high=101, volume=100)
        rows[first+58].update(close=101, volume=300)
        rows[first+60]["close"] = 99

        def forecast(series, t, cache):
            return {k:dict(score=20 if k=="AAPL" and first+59 <= t <= first+61 else 10,
                           mean=0, shrink=0, trend=False, sector=ISSUERS[k][1],
                           vol=4.01 if t==first+61 else 4) for k in POOL}

        key = model.TREND_OR_VERSION
        self.assertNotIn(key, model.LIVE)
        self.assertNotIn(key, model.HISTORY)
        with patch.object(model, "signals", forecast):
            report = model.replay_trend_or(data, DAY)
            rows.append(dict(date=NEXT, close=1, volume=999))
            self.assertEqual(report, model.replay_trend_or(data, DAY))
            rows[first+60]["volume"] = 200
            changed = model.replay_trend_or(data, DAY)
        self.assertEqual(report["version"], key)
        self.assertEqual(report["first_signal_day"], rows[first]["date"])
        self.assertEqual(report["last_signal_day"], rows[-3]["date"])
        self.assertEqual(report["end"], DAY)
        self.assertEqual(set(report["metrics"]), {"ridge", "trend", key})
        self.assertEqual(report["metrics"]["trend"]["activity_windows"][0]["buy_usd"], 0)
        self.assertEqual(report["metrics"]["ridge"], changed["metrics"]["ridge"])
        # 第 60 次开盘买 200 股。当天收盘量差归零只会提前下一段的退出。
        windows = report["metrics"][key]["activity_windows"]
        self.assertEqual(windows[0], changed["metrics"][key]["activity_windows"][0])
        self.assertEqual((windows[0]["buy_usd"], windows[0]["buy_fees_usd"]), (20000, 10))
        # 原情景按 99 美元收盘重算预算，次日增持一股，波动超限后卖出 201 股。
        self.assertEqual((windows[1]["buy_usd"], windows[1]["buy_fees_usd"]), (100, .05))
        self.assertEqual((windows[1]["sell_usd"], windows[1]["sell_fees_usd"]), (20100, 10.05))
        self.assertEqual([p[key] for p in report["curve"][59:62]], [-.21, -.01005, -.0201])
        self.assertEqual(changed["curve"][60][key], -.02)

    def test_high_volume_rank_boundary_and_cutoff(self):
        rows = [dict(volume=v) for v in [999] + list(range(1, 50)) + [45.5, 999]]
        self.assertRaises(ValueError, model._high_volume, rows, 48)
        self.assertTrue(model._high_volume(rows, 50))
        rows[50]["volume"] = 45
        self.assertFalse(model._high_volume(rows, 50))
        rows[50]["volume"] = 44
        self.assertFalse(model._high_volume(rows, 50))

    def test_volume_entry_only_filters_new_positions_and_keeps_risk_exit(self):
        data = deepcopy(self.raw)
        rows = data["AAPL"]
        first = len(rows) - model.DAYS - 1
        for row in rows:
            row.update(open=100, close=100, low=99, high=101, volume=100)
        rows[first+1]["volume"] = 200
        rows[first+3]["volume"] = 300

        def forecast(series, t, cache):
            return {k:dict(score=20 if k=="AAPL" else 0, mean=0, shrink=0,
                           sector=ISSUERS[k][1], vol=5 if t==first+3 else 1) for k in POOL}

        key = model.VOLUME_ENTRY_VERSION
        self.assertNotIn(key, model.HISTORY)
        self.assertNotIn(key, model.LIVE)
        with patch.object(model, "signals", forecast):
            report = model.replay_volume_entry(data, DAY)
            rows.append(dict(date=NEXT, open=1, volume=999))
            self.assertEqual(report, model.replay_volume_entry(data, DAY))
            rows[first+60]["volume"] = 500
            changed = model.replay_volume_entry(data, DAY)
        self.assertEqual(report["version"], key)
        self.assertEqual(set(report["metrics"]), {key, "ridge"})
        self.assertIsNone(report["validation"]["reality_check"])
        self.assertEqual(report["first_signal_day"], rows[first]["date"])
        self.assertEqual(report["last_signal_day"], rows[-3]["date"])
        self.assertEqual(report["end"], DAY)
        self.assertEqual(report["curve"][0]["ridge"], -.01)
        # 第一天收盘放量，第二天开盘买 200 股。扣费后预算只够 199 股，
        # 第三天减 1 股付 0.05 美元，第四天因波动超限清仓付 9.95 美元。
        self.assertEqual([p[key] for p in report["curve"][:4]], [0, -.01, -.01005, -.02])
        windows = report["metrics"][key]["activity_windows"]
        self.assertEqual((windows[0]["buy_fees_usd"], windows[0]["sell_fees_usd"]), (10, 10))
        later = changed["metrics"][key]["activity_windows"]
        self.assertEqual(windows[0], later[0])
        self.assertEqual(windows[1]["buy_usd"], 0)
        self.assertEqual(later[1]["buy_usd"], 19900)
        self.assertEqual(report["metrics"]["ridge"], changed["metrics"]["ridge"])

    def test_staggered_buys_cutoff_fees_and_daily_exits(self):
        data = deepcopy(self.raw)
        rows = data["AAPL"]
        first = model.LENGTH - model.DAYS - 1
        for row in rows:
            row.update(open=100, close=100, low=99, high=101, volume=100)

        def forecast(series, t, cache):
            eligible = t <= first+3 or series["AAPL"][t]["volume"] > 100
            return {k:dict(score=20 if eligible and k=="AAPL" else 0, mean=0, shrink=0,
                           sector=ISSUERS[k][1], vol=5 if t==first+3 else 1) for k in POOL}

        with patch.object(model, "signals", forecast):
            report = model.replay_staggered_buys(data, DAY)
            rows.append(dict(date=NEXT, open=1, volume=999))
            self.assertEqual(report, model.replay_staggered_buys(data, DAY))
            rows[first+60]["volume"] = 200
            changed = model.replay_staggered_buys(data, DAY)

        keys = [f"us-stagger-buy-v1-{i}" for i in range(3)]
        self.assertEqual(report["version"], "us-stagger-buy-v1")
        self.assertEqual(set(report["metrics"]), {"ridge", *keys})
        self.assertTrue(set(keys).isdisjoint(model.HISTORY | model.LIVE))
        self.assertIsNone(report["validation"]["reality_check"])
        self.assertEqual(report["first_signal_day"], rows[first]["date"])
        self.assertEqual(report["last_signal_day"], rows[-3]["date"])
        self.assertEqual(report["end"], DAY)
        # 买入 200 股付 10 美元，次日预算下调一股。第四次开盘全部因风险退出。
        expected = [[-.01, -.01005, -.01005, -.02], [0, -.01, -.01005, -.02],
                    [0, 0, -.01, -.02]]
        self.assertEqual(changed["curve"][:60], report["curve"][:60])
        for i, key in enumerate(keys):
            self.assertEqual([p[key] for p in report["curve"][:4]], expected[i])
            windows = changed["metrics"][key]["activity_windows"]
            self.assertEqual(windows[0], report["metrics"][key]["activity_windows"][0])
            self.assertEqual((windows[0]["buy_fees_usd"], windows[0]["sell_fees_usd"]), (10, 10))
            # 首段末收盘的一日信号仅允许第零组在次段首日买入，不补单。
            self.assertEqual(windows[1]["buy_usd"], 19900 if i==0 else 0)
            self.assertEqual(windows[1]["sell_fees_usd"], 9.95 if i==0 else 0)

    def test_activity_counts_only_filled_shares_and_includes_idle_days(self):
        book=ledger.new()
        days=[]
        for day,price,target in [(DAY,100,1200),(NEXT,110,0)]:
            bars={"SPY":dict(date=day,open=price,volume=1,source="synthetic")}
            equity=ledger.balance(book,{"SPY":price})
            fills=ledger.execute(book,day,ledger.orders(book,{"SPY":target}),bars)
            days.append((day,equity,fills))
        # 首日仅能买 999 股，卖出前资产含剩余现金和隔夜涨幅。
        days.append((model.cal.shift(NEXT),ledger.balance(book,{}),[]))
        report=model._activity(days)
        self.assertEqual((report["buy_usd"],report["sell_usd"]),(99900,109890))
        self.assertEqual((report["buy_fees_usd"],report["sell_fees_usd"]),(49.95,54.95))
        self.assertEqual(report["daily_turnover_pct"],round(100*(.999+109890/109940.05)/3,6))

    def test_activity_uses_prior_close_and_ignores_future_prices(self):
        data=deepcopy(self.raw)
        rows=data["SPY"]
        rows[-241]["close"]=100
        rows[-240]["open"]=90
        with patch.object(model,"signals",return_value={}), patch.object(model,"HISTORY",{"SPY":"SPY"}):
            before=model.replay(data)["metrics"]["SPY"]
            rows[-240]["close"]=105
            rows[-180]["open"]=120
            after=model.replay(data)["metrics"]["SPY"]
        self.assertEqual(before["first_day_activity"]["buy_usd"],999*90)
        self.assertEqual(before["position_costs"]["entry"],
                         dict(trades=1,amount_usd=999*90,fees_usd=44.96))
        self.assertEqual(before["first_day_activity"],after["first_day_activity"])
        self.assertEqual(before["activity_windows"][0],after["activity_windows"][0])
        self.assertEqual(before["activity_windows"][0]["daily_turnover_pct"],89.91/60)

    def test_buffer_position_costs_follow_signal_close_and_risk_exit(self):
        data=deepcopy(self.raw)
        rows=data["AAPL"][-241:]
        for row in rows:
            row.update(open=100,close=100,low=90,high=130)
        rows[60]["close"]=125

        def signals(series,t,cache):
            i=t-(len(series["SPY"])-241)
            score={59:11,60:5,61:11}.get(i,0)
            return {k:dict(score=score if k=="AAPL" else 0,mean=0,shrink=0,
                           sector=ISSUERS[k][1],vol=5 if i==61 else 1) for k in POOL}

        with patch.object(model,"signals",signals), patch.object(model,"HISTORY",{"buffer":"持仓缓冲"}):
            result=model.replay(data)["metrics"]["buffer"]
            rows[61]["open"]=120
            changed=model.replay(data)["metrics"]["buffer"]
        first,second,*_=result["activity_windows"]
        self.assertEqual(first,changed["activity_windows"][0])
        self.assertEqual(first["end"],rows[60]["date"])
        self.assertEqual(first["position_costs"]["entry"],dict(trades=1,amount_usd=20000,fees_usd=10))
        # 收盘资产 104990 美元，次日按 125 美元冻结为 167 股，随后波动超限退出。
        costs=second["position_costs"]
        self.assertEqual(costs["resize"],dict(trades=1,amount_usd=3300,fees_usd=1.65))
        self.assertEqual(costs["exit"],dict(trades=1,amount_usd=16700,fees_usd=8.35))
        self.assertEqual(changed["position_costs"]["resize"]["amount_usd"],33*120)

    def test_shortfall_uses_frozen_order_and_marks_remainder_once(self):
        data=deepcopy(self.raw)
        rows=data["SPY"][-241:]
        for row in rows:
            row.update(open=100,close=100,high=120,low=80)
        rows[1].update(open=110,close=115)
        for row in rows[2:]:
            row.update(open=115,close=115)

        def report():
            with patch.object(model,"signals",return_value={}), patch.object(model,"HISTORY",{"SPY":"SPY"}):
                return model.replay(data)["metrics"]["SPY"]

        result=report()
        first,*rest=result["shortfall_windows"]
        # 信号收盘锁定 999 股，跳空后只能买 908 股。纸面盈利减实际净盈利。
        self.assertEqual(first["gap_usd"],908*10)
        self.assertEqual(first["unfilled_usd"],91*15)
        self.assertEqual(first["fees_usd"],49.94)
        self.assertEqual(ledger.cents(first["total_usd"]),
                         999*1500-ledger.cents(result["pnl_windows"][0]["net_usd"]))
        self.assertTrue(all(w["total_usd"]==0 for w in rest))
        rows[1]["close"]=95
        changed=report()["shortfall_windows"][0]
        self.assertEqual(changed["unfilled_usd"],-91*5)
        self.assertEqual(changed["gap_usd"],first["gap_usd"])
        self.assertEqual(changed["fees_usd"],first["fees_usd"])

    def test_shortfall_sale_and_unsettled_cash_across_windows(self):
        data=deepcopy(self.raw)
        for k in ("SPY","QQQ"):
            for row in data[k][-241:]:
                row.update(open=100,close=100,high=120,low=80)
        rows=data["SPY"][-240:]
        rows[60]["open"]=110
        data["QQQ"][-180]["close"]=105

        def report():
            plans=[({"SPY":999}, {})]*60 + [({"QQQ":1}, {})] + [({}, {})]*179
            with patch.object(model,"signals",return_value={}), patch.object(model,"allocate",side_effect=plans), \
                    patch.object(model,"HISTORY",{"SPY":"SPY"}):
                return model.replay(data)["metrics"]["SPY"]

        result=report()
        first,second,*rest=result["shortfall_windows"]
        self.assertEqual(first["total_usd"],49.95)
        self.assertEqual(result["activity_windows"][1]["position_costs"]["entry"],
                         dict(trades=0,amount_usd=0,fees_usd=0))
        # 卖出款未结算，剩余 50.05 美元无法买入一股，次日不补单。
        self.assertEqual(second,dict(start=rows[60]["date"],end=rows[119]["date"],
                                     gap_usd=-9990,unfilled_usd=5,fees_usd=54.95,total_usd=-9930.05))
        self.assertEqual(result["shortfall"]["fees_usd"],result["costs"])
        self.assertEqual(result["shortfall"]["total_usd"],-9880.10)
        rows[60]["open"]=90
        changed=report()["shortfall_windows"]
        self.assertEqual(changed[0],first)
        self.assertEqual(changed[1]["gap_usd"],9990)

    def test_tail_loss_ranks_percentages_and_preserves_gains(self):
        values=[10000, 9900, 9801, 98010, 97520]+[97520]*55
        closes=list(enumerate(values))
        # 最后的 490 美分损失占比最小，前两次并列的 1% 损失均计入。
        self.assertEqual(model._es95(closes,10000)["loss_pct"],round((2+49000/98010)/3,6))
        rising=[(i,10000+i) for i in range(1,61)]
        self.assertLess(model._es95(rising,10000)["loss_pct"],0)

    def test_tail_loss_uses_net_closes_and_keeps_window_cutoff(self):
        data=deepcopy(self.raw)
        rows=data["SPY"][-240:]
        data["SPY"][-241]["close"]=100
        for row in rows:
            row.update(open=100,close=100,high=100,low=80)
        with patch.object(model,"signals",return_value={}), patch.object(model,"HISTORY",{"SPY":"SPY"}):
            flat=model.replay(data)["metrics"]["SPY"]
            for row in rows[60:]:
                row.update(open=80,close=80)
            changed=model.replay(data)["metrics"]["SPY"]
        # 首日买入 999 股，费用 49.95 美元。其余平盘日也参加排序。
        first=flat["es95_windows"][0]
        self.assertEqual(first["loss_pct"],round(100*49.95/100000/3,6))
        self.assertEqual(changed["es95_windows"][0],first)
        second=changed["es95_windows"][1]
        self.assertEqual((second["start"],second["end"],second["tail_days"]),
                         (rows[60]["date"],rows[119]["date"],3))
        gap=999*20/(100000-49.95)
        self.assertEqual(second["loss_pct"],round(100*gap/3,6))
        self.assertEqual(changed["es95"]["tail_days"],12)
        self.assertEqual(changed["es95"]["loss_pct"],round(100*(gap+49.95/100000)/12,6))

    def test_pnl_follows_filled_positions_across_window_boundary(self):
        data=deepcopy(self.raw)
        rows=data["SPY"][-240:]
        for row in rows:
            row.update(open=100,close=100,high=120,low=80)
        rows[59]["close"]=105
        rows[60].update(open=110,close=85)

        def windows():
            # 第一段末日超额申购，第二段首日清仓。其后只发生资金结算。
            plans=[({}, {}) for _ in rows]
            plans[59]=({"SPY":1200}, {})
            with patch.object(model,"signals",return_value={}), patch.object(model,"allocate",side_effect=plans), \
                    patch.object(model,"HISTORY",{"SPY":"SPY"}):
                return model.replay(data)["metrics"]["SPY"]["pnl_windows"]

        first,second,*rest=windows()
        # 实买 999 股，每股日内和隔夜各赚 5 美元，卖出后的下跌不计。
        self.assertEqual((first["overnight_usd"],first["intraday_usd"],first["net_usd"]),
                         (0,4995,4945.05))
        self.assertEqual((second["overnight_usd"],second["intraday_usd"],second["net_usd"]),
                         (4995,0,4940.05))
        self.assertTrue(all(w["net_usd"]==0 for w in rest))
        rows[60].update(open=90,close=115)
        changed=windows()
        self.assertEqual(changed[0],first)
        self.assertEqual(changed[1]["overnight_usd"],-14985)

    def test_drawdown_ties_and_later_deeper_loss(self):
        start=ledger.START
        path=[("a",start),("b",start)]
        self.assertIsNone(model._max_drawdown(path))
        path.extend([("c",start-1),("d",start-1),("e",start),("f",start-1)])
        episode=model._max_drawdown(path)
        self.assertEqual((episode["peak"],episode["trough"],episode["recovered"]),("b","c","e"))
        self.assertEqual(episode["underwater_days"],2)
        path.append(("g",start-2))
        self.assertEqual(model._max_drawdown(path)["trough"],"g")

    def test_drawdown_cutoff_includes_fees_and_waits_for_recovery(self):
        data=deepcopy(self.raw)
        rows=data["SPY"][-241:]
        for row in rows:
            row.update(open=100,close=100,high=102,low=99)
        with patch.object(model,"signals",return_value={}), patch.object(model,"HISTORY",{"SPY":"SPY"}):
            flat=model.replay(data)["metrics"]["SPY"]
            for row in rows[61:]:
                row["close"]=101
            changed=model.replay(data)["metrics"]["SPY"]
        first=flat["drawdown_to_date"][0]
        self.assertEqual(first,changed["drawdown_to_date"][0])
        self.assertEqual(first["as_of"],rows[60]["date"])
        after_fee=ledger.START-ledger.cost(999*10000)
        self.assertEqual(first["episode"],dict(peak=None,trough=rows[1]["date"],recovered=None,
                                              underwater_days=60,depth_pct=round(100*(1-after_fee/ledger.START),4)))
        self.assertEqual(flat["drawdown_to_date"][-1]["episode"]["underwater_days"],240)
        second=changed["drawdown_to_date"][1]["episode"]
        self.assertEqual(second,dict(first["episode"],recovered=rows[61]["date"]))

    def test_validation_waits_for_second_open_across_windows(self):
        data=deepcopy(self.raw)
        symbol=next(iter(POOL))
        rows=data[symbol][-240:]
        for row in rows:
            row.update(open=100,close=100,high=102,low=99)

        def forecast(series,t,cache):
            # 仅在第 59 个执行日收盘预测一次非零收益。
            bp=100 if series[symbol][t]["date"]==rows[58]["date"] else 0
            return {symbol:dict(mean=0,score=bp,shrink=bp/2)}

        with patch.object(model,"signals",side_effect=forecast), patch.object(model,"HISTORY",{"SPY":"SPY"}):
            flat=model.replay(data)
            for row in rows[60:]:
                row["open"]=101
            changed=model.replay(data)
        windows=changed["validation"]["windows"]
        self.assertEqual([w["count"] for w in windows],[59,60,60,60])
        self.assertEqual(windows[0],flat["validation"]["windows"][0])
        self.assertIsNone(windows[0]["score"])
        self.assertEqual((windows[1]["start"],windows[1]["end"]),(rows[60]["date"],rows[119]["date"]))
        self.assertEqual((windows[1]["score"],windows[1]["shrink"]),(100,75))
        self.assertEqual(changed["validation"]["shrink"],75)
        self.assertEqual(changed["metrics"],flat["metrics"])

    def test_rank_ic_uses_daily_pairs_and_second_open_cutoff(self):
        data = deepcopy(self.raw)
        keys = list(POOL)[:3]
        first = len(data["SPY"]) - model.DAYS
        for j, k in enumerate(keys):
            for i, row in enumerate(data[k][first:]):
                row.update(open=100 if i < 59 else 100+j, close=100, low=95, high=105)

        def forecast(series, t, cache):
            # 仅第 59 日收盘的收缩预测有区分度，收益在第 61 日开盘揭晓。
            return {k: dict(mean=0, score=j, shrink=-j if t == first+58 else 0)
                    for j, k in enumerate(keys)}

        with patch.object(model, "signals", side_effect=forecast), patch.object(model, "HISTORY", {"SPY":"SPY"}):
            before = model.replay(data)
            for k in keys:
                for row in data[k][first+60:]:
                    row["open"] = 100
            after = model.replay(data)
        a, b = after["validation"]["windows"][:2]
        self.assertEqual(a, before["validation"]["windows"][0])
        self.assertEqual(a["rank_ic"]["score"], dict(ic=1, ic_days=1))
        self.assertEqual(a["rank_ic"]["shrink"], dict(ic=None, ic_days=0))
        self.assertEqual(b["rank_ic"]["score"], dict(ic=-1, ic_days=1))
        self.assertEqual(after["validation"]["rank_ic"]["score"], dict(ic=0, ic_days=2))
        self.assertEqual(after["validation"]["rank_ic"]["shrink"], dict(ic=1, ic_days=1))
        self.assertEqual(before["metrics"], after["metrics"])

    def test_rank_ic_uses_average_ranks_for_ties(self):
        scores = [dict(score=x, shrink=0) for x in (10, 10, 30)]
        daily = model._rank_ic(scores, [1, 2, 3])
        self.assertAlmostEqual(daily["score"], math.sqrt(3)/2)
        self.assertIsNone(daily["shrink"])

    def test_stationary_blocks_wrap_and_restart(self):
        with patch.object(model, "Random") as factory:
            rng = factory.return_value
            rng.randrange.side_effect = [3, 1]
            rng.random.side_effect = [.9, .05, .3]
            self.assertEqual(list(model._stationary_indices(4, rng)), [3, 0, 1, 2])

    def test_reality_check_centers_each_method_before_taking_max(self):
        flat = [(DAY, ledger.START), (NEXT, ledger.START)]
        closes = {k: flat for k in ("ridge", *model.TESTS)}
        self.assertEqual(model._reality_check(closes)["p_value"], 1)
        closes["buffer"] = [(DAY, 11000000), (NEXT, 10100000)]
        closes["trend"] = [(DAY, 9000000), (NEXT, 9900000)]
        # 重抽首日时缓冲法超出观测值，重抽次日时趋势法超出。
        # 按原顺序抽两日时各方法中心化后均为零。
        draws = [[0, 0], [1, 1]] + [[0, 1]]*498
        with patch.object(model, "_stationary_indices", side_effect=draws):
            check = model._reality_check(closes)
        self.assertEqual(check["p_value"], 3/501)
        self.assertAlmostEqual(check["mean_log_excess_bp"]["buffer"], math.log(1.01)*5000, places=5)
        closes["trend"] = flat[::-1]
        self.assertRaises(ValueError, model._reality_check, closes)

    def test_reality_check_uses_net_books_through_cutoff(self):
        data = deepcopy(self.raw)
        for row in data["AAPL"]:
            row.update(open=100, close=100, low=99, high=101)
        methods = {k:k for k in ("ridge", *model.TESTS)}

        def target(method, scores, book, prices):
            return ({"AAPL": 200} if method == "buffer" else {}), {}

        with patch.object(model, "signals", return_value={}), patch.object(model, "allocate", target), \
                patch.object(model, "HISTORY", methods):
            before = model.replay(model.panel(data, DAY))["validation"]["reality_check"]
            data["AAPL"].append(dict(date=NEXT, open=120, close=130))
            after = model.replay(model.panel(data, DAY))["validation"]["reality_check"]
        self.assertEqual(before, after)
        self.assertEqual((before["as_of"], before["days"]), (DAY, 240))
        # 全期价格不变，只有首日买入 200 股的 10 美元费用。
        expected = math.log(99990/100000)*10000/240
        self.assertAlmostEqual(before["mean_log_excess_bp"]["buffer"], expected, places=5)

    def test_history_uses_only_price_controls_and_open_prices(self):
        result=model.replay(self.raw)
        check=result["validation"]["reality_check"]
        self.assertEqual(set(check["mean_log_excess_bp"]),set(model.TESTS))
        for key, bp in check["mean_log_excess_bp"].items():
            ratio=result["metrics"][key]["total"]/result["metrics"]["ridge"]["total"]
            self.assertAlmostEqual(bp, math.log(ratio)*10000/240, places=5)
        self.assertEqual(result["days"],240)
        self.assertNotIn("rivals",result["metrics"])
        self.assertEqual(result["validation"]["count"],239*len(POOL))
        self.assertEqual([w["count"] for w in result["validation"]["windows"]],
                         [n*len(POOL) for n in (59,60,60,60)])
        self.assertEqual(result["metrics"]["equal"]["trades"],12)
        self.assertEqual(result["metrics"]["QQQ"]["trades"],1)
        for k,m in result["metrics"].items():
            self.assertEqual([w["as_of"] for w in m["drawdown_to_date"]],
                             [w["end"] for w in m["activity_windows"]])
            episode=m["drawdown_to_date"][-1]["episode"]
            self.assertEqual(episode["depth_pct"] if episode else 0,m["drawdown_pct"])
            self.assertEqual(len(m["windows"]),4)
            windows=m["activity_windows"]
            self.assertEqual(sum(g["trades"] for g in m["position_costs"].values()),m["trades"])
            for key,group in m["position_costs"].items():
                for field,value in group.items():
                    self.assertAlmostEqual(sum(w["position_costs"][key][field] for w in windows),value)
            for w in windows:
                groups=w["position_costs"].values()
                self.assertAlmostEqual(sum(g["amount_usd"] for g in groups),w["buy_usd"]+w["sell_usd"])
                self.assertAlmostEqual(sum(g["fees_usd"] for g in groups),w["buy_fees_usd"]+w["sell_fees_usd"])
            self.assertEqual(len(windows),4)
            self.assertEqual(len(m["pnl_windows"]),4)
            total=ledger.START
            for i,w in enumerate(windows):
                pnl=m["pnl_windows"][i]
                self.assertEqual((pnl["start"],pnl["end"]),(w["start"],w["end"]))
                net=ledger.cents(pnl["overnight_usd"])+ledger.cents(pnl["intraday_usd"])
                net-=ledger.cents(w["buy_fees_usd"])+ledger.cents(w["sell_fees_usd"])
                self.assertEqual(net,ledger.cents(pnl["net_usd"]))
                total+=net
                self.assertEqual((w["start"],w["end"],w["days"]),
                                 (result["curve"][60*i]["day"],result["curve"][60*i+59]["day"],60))
            self.assertEqual(total,ledger.cents(m["total"]))
            self.assertEqual(sum(ledger.cents(w[key]) for w in windows
                                 for key in ("buy_fees_usd","sell_fees_usd")),ledger.cents(m["costs"]))
            if k in ("equal","QQQ","SPY"):
                self.assertTrue(all(w["daily_turnover_pct"]==0 for w in windows[1:]))
            self.assertAlmostEqual(result["curve"][-1][k],m["net_pct"],places=3)
        # 从首日开盘、冻结股数及示例费用独立复算 ETF 的期末美元余额。
        rows=self.raw["SPY"]
        op,close=ledger.cents(rows[-240]["open"]),ledger.cents(rows[-1]["close"])
        qty=int(ledger.START/1.0005 // ledger.cents(rows[-241]["close"]))
        while qty*op+ledger.cost(qty*op)>ledger.START:
            qty-=1
        expected=ledger.START+qty*(close-op)-ledger.cost(qty*op)
        self.assertEqual(result["metrics"]["SPY"]["total"],expected/100)


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.bars=prices()
        self.q=quotes(self.bars)
        self.e=evidence()
        self.state=live.empty()
        live.close(self.state,self.bars)
        live.freeze(self.state,self.bars,self.e,BEFORE)

    def test_same_open_single_execution_and_no_late_creation(self):
        self.assertEqual(self.state["plan"]["open_bjt"],"2026-12-15 22:30")
        self.assertEqual(live.beijing_open("2026-07-06"),"2026-07-06 21:30")
        self.assertRaises(ValueError,live.freeze,self.state,self.bars,self.e,BEFORE)
        no_plan=live.empty()
        live.close(no_plan,self.bars)
        self.assertRaises(ValueError,live.freeze,no_plan,self.bars,self.e,OPEN)
        first=live.quotes(self.state,self.q,OPEN)
        self.assertEqual(first["signal_day"],DAY)
        books=deepcopy(self.state["books"])
        self.assertEqual(books["equal"]["count"],12)
        self.assertEqual(books["SPY"]["count"],1)
        self.assertEqual(first["fills"]["QQQ"][0]["price"],round(self.q["QQQ"]["open"],2))
        self.assertIsNone(live.quotes(self.state,self.q,OPEN))
        self.assertEqual(self.state["books"],books)
        self.assertEqual(self.state["status"],"executed")
        self.assertEqual(self.state["curve"],[])
        updated={k:rows+[dict(date=NEXT,close=rows[-1]["close"]+2)] for k,rows in self.bars.items()}
        live.close(self.state,updated)
        self.assertEqual(len(self.state["curve"]),1)
        self.assertRaises(ValueError,live.close,self.state,updated)
        self.assertRaises(ValueError,live.quotes,self.state,self.q,OPEN)

    def test_expired_never_replaced_or_backfilled(self):
        at=OPEN+timedelta(minutes=24)
        self.assertIsNone(live.quotes(self.state,self.q,at))
        self.assertEqual(self.state["status"],"expired")
        self.assertEqual(self.state["skipped"],[NEXT])
        self.assertFalse(self.state["started"])
        self.assertEqual(self.state["books"]["SPY"]["count"],0)
        self.assertIsNone(live.quotes(self.state,self.q,at))
        self.assertEqual(self.state["skipped"],[NEXT])

    def test_bad_quotes_cannot_partially_commit(self):
        original=deepcopy(self.state)
        for key,val in [("date",DAY),("asof",NEXT+" 09:40:00"),("volume",0),("open",1.)]:
            q=deepcopy(self.q)
            q["MSFT"][key]=val
            self.assertRaises(ValueError,live.quotes,self.state,q,OPEN)
            self.assertEqual(self.state,original)
        del self.q["SPY"]
        self.assertRaises(ValueError,live.quotes,self.state,self.q,OPEN)
        self.assertEqual(self.state,original)

    def test_post_open_and_failed_reports_are_read_only(self):
        with TemporaryDirectory() as tmp, patch("us_service.sources.utc",return_value=OPEN), \
              patch("us_service.us.history",side_effect=lambda k,t:self.bars[k]), \
              patch("us_service.sources.collect") as collect, patch("us_service.us.batch",return_value=self.q), \
              patch.object(model,"replay",return_value={"end":DAY}):
            desk=USDesk(tmp)
            desk.tick()
            desk.view()
            self.assertFalse(desk.view()["live"]["plan"])
            self.assertEqual(desk.state["status"],"waiting")
            collect.assert_not_called()
            self.assertFalse((Path(tmp)/"runs"/"cn").exists())

    def test_service_restart_atomic_execution_and_isolation(self):
        with TemporaryDirectory() as tmp, patch("us_service.sources.utc",return_value=BEFORE) as clock, \
              patch("us_service.us.history",side_effect=lambda k,t:self.bars[k]) as get, \
              patch("us_service.sources.collect",return_value=self.e) as collect, \
              patch.object(model,"replay",return_value={"end":DAY}) as replay:
            desk=USDesk(tmp)
            desk.tick()
            old=desk.ledger.read_bytes()
            frozen=(desk.root/"decisions"/(DAY+".json")).read_bytes()
            for _ in range(2):
                desk=USDesk(tmp)
                desk.tick()
                self.assertEqual(desk.ledger.read_bytes(),old)
            clock.return_value=OPEN
            with patch("us_service.us.batch",return_value=self.q):
                with patch("us_service.dump",side_effect=OSError()):
                    self.assertRaises(OSError,desk.tick)
                    self.assertEqual(desk.state["status"],"pending")
                desk.tick()
                desk=USDesk(tmp)
                desk.tick()
                before=desk.ledger.read_bytes()
                self.assertEqual(desk.view()["live"]["accounts"]["SPY"]["trades"],1)
                self.assertEqual(before,desk.ledger.read_bytes())
            self.assertEqual((desk.root/"decisions"/(DAY+".json")).read_bytes(),frozen)
            self.assertEqual(load(desk.root/"executions"/(NEXT+".json"),{})["day"],NEXT)
            self.assertEqual(get.call_count,len(SYMBOLS))
            self.assertEqual(collect.call_count,1)
            replay.assert_called_once()
            self.assertFalse((Path(tmp)/"runs"/"cn").exists())
