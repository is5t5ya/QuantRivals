"""截断重算、风险预算、历史隔离及模拟账本恢复。"""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from agent import planner, us_research as model, us_forward as live
from core import us_book as ledger
from core.files import load
from markets import us_evidence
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

    def test_premarket_news_cutoff_through_opening_fees(self):
        # 盘前取得新闻，一分钟后冻结。观察后、冻结前发布的标题也不可回填。
        freeze_at = BEFORE + timedelta(minutes=1)

        def run(second):
            data = evidence(at=freeze_at)
            asset = data["assets"]["AAPL"]
            url = asset["news"]["url"]
            feed = f"""<rss><channel>
                <item><title>Apple falls</title><link>{url}/a</link>
                <pubDate>15 Dec 2026 07:00:00 -0500</pubDate></item>
                <item><title>Apple beats forecasts</title><link>{url}/b</link>
                <pubDate>15 Dec 2026 12:00:{second:02d} GMT</pubDate></item>
                </channel></rss>"""
            asset["finance"]["vote"] = 0
            with patch.object(us_evidence, "read", return_value=feed.encode()), \
                    patch.object(us_evidence, "utc", return_value=BEFORE):
                asset["news"] = us_evidence.news("AAPL")
            state = live.empty()
            live.close(state, self.raw)
            plan = live.freeze(state, self.raw, data, freeze_at)
            execution = live.quotes(state, quotes(self.raw), OPEN)
            return plan, execution

        plan, execution = run(1)
        self.assertEqual(run(59), (plan, execution))
        self.assertEqual((plan["day"], execution["day"]), (DAY, NEXT))
        news = plan["evidence"]["assets"]["AAPL"]["news"]
        self.assertEqual([x["published"] for x in news["items"]], [BEFORE.isoformat()])
        self.assertEqual(plan["reviews"]["AAPL"]["factor"], .5)
        qty = 1_000_000 // ledger.cents(self.raw["AAPL"][-1]["close"])  # 一万美元
        self.assertEqual(plan["targets"]["rivals"]["AAPL"], qty)
        fill = next(f for f in execution["fills"]["rivals"] if f["code"] == "AAPL")
        amount = qty * ledger.cents(quotes(self.raw)["AAPL"]["open"])
        self.assertEqual(fill["filled"], qty)
        self.assertEqual(ledger.cents(fill["fee"]), (amount * 5 + 5000) // 10000)

        # 将正面消息提前至观察瞬间，两票抵消，纯量价对照不受影响。
        neutral, other = run(0)
        self.assertEqual(neutral["reviews"]["AAPL"]["factor"], 1)
        self.assertEqual(neutral["targets"]["rivals"]["AAPL"], plan["targets"]["ridge"]["AAPL"])
        self.assertGreater(neutral["targets"]["rivals"]["AAPL"], qty)
        self.assertEqual(other["fills"]["ridge"], execution["fills"]["ridge"])

    def test_history_uses_only_price_controls_and_open_prices(self):
        result=model.replay(self.raw)
        self.assertEqual(result["days"],240)
        self.assertNotIn("rivals",result["metrics"])
        self.assertEqual(result["validation"]["count"],239*len(POOL))
        windows=result["validation"]["windows"]
        self.assertEqual([w["count"] for w in windows],[d*len(POOL) for d in (59,60,60,60)])
        for i,w in enumerate(windows):
            self.assertEqual(w["start"],result["curve"][60*i]["day"])
            self.assertEqual(w["end"],result["curve"][60*i+59]["day"])
            self.assertEqual(w["last_signal"],self.raw["SPY"][-183+60*i]["date"])
        self.assertEqual(result["metrics"]["equal"]["trades"],12)
        self.assertEqual(result["metrics"]["QQQ"]["trades"],1)
        for k,m in result["metrics"].items():
            self.assertEqual(len(m["windows"]),4)
            parts=m["attribution"]
            self.assertEqual(len(parts),4)
            self.assertAlmostEqual(sum(p["costs"] for p in parts),m["costs"])
            for i,p in enumerate(parts):
                self.assertEqual(p["start"],result["curve"][60*i]["day"])
                self.assertEqual(p["end"],result["curve"][60*i+59]["day"])
                self.assertAlmostEqual(p["gross_pct"]-p["cost_bp"]/100,m["windows"][i],delta=.0006)
            self.assertAlmostEqual(result["curve"][-1][k],m["net_pct"],places=3)
        # 从首日开盘、冻结股数及示例费用独立复算 ETF 的期末美元余额。
        rows=self.raw["SPY"]
        op,close=ledger.cents(rows[-240]["open"]),ledger.cents(rows[-1]["close"])
        qty=int(ledger.START/1.0005 // ledger.cents(rows[-241]["close"]))
        while qty*op+ledger.cost(qty*op)>ledger.START:
            qty-=1
        expected=ledger.START+qty*(close-op)-ledger.cost(qty*op)
        self.assertEqual(result["metrics"]["SPY"]["total"],expected/100)

    def test_validation_waits_for_second_open_across_windows(self):
        data=deepcopy(self.raw)
        for row in data["AAPL"][-240:]:
            row.update(open=100.,close=100.,high=102.,low=99.)
        scores={"AAPL":dict(mean=0.,score=100.,shrink=25.,ensemble=50.)}
        with patch.object(model,"signals",return_value=scores), patch.object(model,"allocate",return_value=({},{})):
            before=model.replay(data)["validation"]
            data["AAPL"][-180]["open"]=101.
            after=model.replay(data)["validation"]
        first,second=after["windows"][:2]
        self.assertEqual(first,before["windows"][0])
        self.assertIsNone(first["score"])
        self.assertEqual(second["first_signal"],data["SPY"][-182]["date"])
        # 第 61、62 日分别兑现上涨和回落，其余日期实际收益为零。
        down=(100/101-1)*10000
        for key,pred in (("score",100),("shrink",25),("ensemble",50)):
            for segment,n in ((second,60),(after,239)):
                loss=(100-pred)**2+(down-pred)**2+(n-2)*pred**2
                self.assertEqual(segment[key],round(100*(1-loss/(100**2+down**2)),4))

    def test_cost_windows_use_filled_shares_and_carry_positions(self):
        data=deepcopy(self.raw)
        for row in data["AAPL"][-241:]:
            row.update(open=100.,close=100.,high=101.,low=99.)
        data["AAPL"][-240].update(open=110.,high=111.)
        # 首次开盘跳空，计划买 1000 股，现金只够 908 股。第 61 日清仓。
        boundary=data["SPY"][-180]["date"]
        def hold(method,scores,book,last):
            if not book["count"]:
                return {"AAPL":1000}, {}
            if book["last_mark"] < data["SPY"][-181]["date"]:
                return {"AAPL":book["positions"]["AAPL"]["qty"]}, {}
            return {}, {}

        with patch.object(model,"signals",return_value={}), patch.object(model,"allocate",hold):
            parts=model.replay(data)["metrics"]["ridge"]["attribution"]
            data["AAPL"][-180].update(open=120.,high=121.)
            changed=model.replay(data)["metrics"]["ridge"]["attribution"]
        self.assertEqual(parts[0],changed[0])
        self.assertEqual(parts[0]["traded"],99880)
        self.assertEqual(parts[0]["turnover_pct"],99.88)
        self.assertEqual(parts[0]["costs"],49.94)
        self.assertEqual(parts[1]["start"],boundary)
        self.assertEqual(parts[1]["initial"],90870.06)
        self.assertEqual(parts[1]["traded"],90800)
        self.assertEqual(parts[1]["costs"],45.4)
        self.assertEqual(parts[1]["turnover_pct"],round(90800/90870.06*100,4))
        self.assertEqual(changed[1]["traded"],108960)
        self.assertEqual(parts[2]["traded"],0)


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
