"""单候选分段回放。以下是预先固定的量价启发式，未经寻优，不能视为原论文复现。"""

from decimal import Decimal
from math import sqrt
from statistics import fmean

from . import planner
from .replay import replay
from .validation import MIN_BARS, WEIGHT, WINDOW

BENCH_VERSION = "bench-v1"  # 方法、回放口径或筛选规则变化时同步升版。
METHODS = {"buffer": "持仓缓冲", "vol_scale": "逆波动降仓",
           "trend": "中期量价趋势", "ensemble": "均值与岭回归等权",
           "vma50": "50 日均线过滤", "ewma20": "指数加权波动降仓"}
PERIOD = 60


def _check(method):
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("研究方法未登记")


def _ewma20_pct(bars):
    """Harvey 等（2018）The Impact of Volatility Targeting，表 5、注 8。

    T 收盘决策，下一交易日开盘模拟。缩仓估计截止 T−1，固定取八个半衰期。
    """
    decay = 2 ** (-1/20)
    squared = mass = 0.
    for a, b in zip(bars[-162:-2], bars[-161:-1]):
        squared = decay * squared + (b["close"]/a["close"] - 1) ** 2
        mass = decay * mass + 1
    return 100 * sqrt(squared / mass)


def _signals(series, quotes, day, cache, method=None):
    """同日同股只拟合一次。缓存仅在同一份快照内共享，键为证券和特征日期。"""
    signals = []
    for code in planner.POOL:
        bars = [b for b in series.get(code, ()) if b["date"] <= day]
        q = quotes.get(code)
        row = dict(code=code, name=q["name"] if q else code, score_bp=None)
        signals.append(row)
        if (not q or q["code"] != code or q["asof"][:10] != day or q["asof"][11:16] < "15:00"
                or len(bars) < MIN_BARS or bars[-1]["date"] != day or bars[-1]["volume"] <= 0
                or abs(q["price"] - bars[-1]["close"]) > .011
                or not all(b["open"] > 0 and b["close"] > 0 for b in bars)):
            continue
        if any(a["date"] >= b["date"] for a, b in zip(bars, bars[1:])):
            raise ValueError("日线须按交易日严格递增")

        def features(i):
            key = code, bars[i]["date"]
            if key not in cache:
                cache[key] = planner.features(bars[:i+1], i)
            return cache[key]

        # 与原模型相同，最后一个训练特征属于 T−2，标签到 T 日开盘为止。
        inds = range(len(bars)-WINDOW-2, len(bars)-2)
        now = features(len(bars)-1)
        ys = [bars[i+2]["open"]/bars[i+1]["open"]-1 for i in inds]
        fitted = planner.fit([features(i) for i in inds], ys, now)
        flow = sum(b["volume"] * ((b["close"] > a["close"]) - (b["close"] < a["close"]))
                   for a, b in zip(bars[-21:-1], bars[-20:]))
        row.update(close=bars[-1]["close"], volatility=round(now[4]*100, 3),
                   trend=now[2] > 0 and flow > 0, fitted=fitted,
                   days=WINDOW, start=bars[inds.start]["date"], end=day)
        if method == "ewma20":
            row["ewma_pct"] = _ewma20_pct(bars)
        if method == "vma50":
            # Brock、Lakonishok 与 LeBaron（1992），Simple Technical Trading Rules
            # and the Stochastic Properties of Stock Returns，表 II。按十进制比较，避免平价误判。
            closes = [Decimal(str(b["close"])) for b in bars[-50:]]
            row["above_ma50"] = closes[-1] * 50 > sum(closes)
    return signals


def _plan(signals, account, day, method):
    held = {p["code"]: p["qty"] for p in account["positions"]}
    weight = {"shrink": WEIGHT, "ensemble": .5}.get(method, 1.)
    items = []
    slots = 4
    for signal in signals:
        item = dict(signal)
        if method != "ewma20":
            item.pop("ewma_pct", None)
        if method != "vma50":
            item.pop("above_ma50", None)
        items.append(item)
        qty = held.get(item["code"], 0)
        item.update(qty=qty, target=qty, reason="历史或当日收盘数据不足，保留仓位")
        fit = item.pop("fitted", None)
        if fit is None:
            slots -= int(qty > 0)
            continue
        impacts = [c * weight * 10000 for c in fit.contributions]
        top = sorted(range(len(impacts)), key=lambda i: -abs(impacts[i]))[:2]
        item.update(target=0, score_bp=fit.predict_bp(weight),
                    drivers=[dict(name=planner.FACTORS[i], bp=round(impacts[i], 2)) for i in top])

    # 缓冲法给仍然合格的持仓优先权，避免因为新买入信号挤出已有仓位。
    priority = sorted((x for x in items if x["score_bp"] is not None),
                      key=lambda x: (method == "buffer" and not x["qty"], -x["score_bp"]))
    for x in priority:
        budget = account["total"] * .20
        vol = x["volatility"]
        if method == "equal":
            x["target"] = int(account["total"] * .80 / len(planner.POOL) / (100*x["close"])) * 100
            x["reason"] = "八股均分 80% 预算"
            continue
        keep = method == "buffer" and x["qty"] > 0
        if x["score_bp"] <= (0 if keep else 10):
            x["reason"] = "持仓分值降至零或以下" if keep else "分值未超过 10 bp"
        elif vol > 4:
            x["reason"] = "20 日波动率高于 4%"
        elif method == "trend" and not x["trend"]:
            x["reason"] = "20 日动量和涨跌日量差未同时为正"
        elif method == "vma50" and not x["above_ma50"]:
            x["reason"] = "收盘价未高于 50 日均线"
        elif slots <= 0:
            x["reason"] = "模拟名额已满"
        else:
            if method == "vol_scale" and vol > 1:
                budget /= vol  # 波动率的单位为百分数。只缩仓，不放大基准仓位。
            elif method == "ewma20":
                budget /= max(1., x["ewma_pct"])
            target = int(budget / (100*x["close"])) * 100
            if keep and x["score_bp"] <= 10:
                target = min(target, x["qty"])
            x["target"] = target
            slots -= int(target > 0)
            x["reason"] = "满足研究条件，按预算取整手" if target else "单股预算不足一手"
    for x in items:
        x["delta"] = x["target"] - x["qty"]
    return dict(date=day, version=BENCH_VERSION+"-"+method, items=items)


def propose(series, quotes, account, day, method):
    """只生成目标。研究程序无权提交委托。"""
    _check(method)
    return _plan(_signals(series, quotes, day, {}, method), account, day, method)


def _compare(windows):
    def rates(key):
        return [w["strategies"][key]["return_pct"] for w in windows]

    candidate = rates("candidate")
    excess = [a-b for a, b in zip(candidate, rates("ridge"))]
    avg = round(fmean(excess), 4) if excess else None
    wins = sum(v > 0 for v in excess)
    equal_wins = sum(a > b for a, b in zip(candidate, rates("equal")))

    def worst(key):
        return max(w["strategies"][key]["max_drawdown_pct"] for w in windows)

    eligible = (len(windows) >= 3 and avg > 0 and wins*2 > len(windows)
                and any(w["strategies"]["candidate"]["trades"] for w in windows)
                and worst("candidate") <= worst("ridge"))
    return dict(wins=wins, equal_wins=equal_wins, mean_excess_pct=avg, eligible=eligible)


def evaluate(series, day, method):
    """从截止日往前取最多四段完整 60 日收益。每段独立从现金出发，共用边界收盘。

    换手按买卖成交金额合计除以期初本金计算，费用另计。平均超额单位为百分点。
    至少三段、有实际模拟成交、均值和多数时段跑赢岭回归、最差段回撤不高于
    岭回归最差段才有资格进入独立观察。此判据只筛选待验证的假设。
    """
    _check(method)
    data = {c:[r for r in series.get(c, ()) if r["date"] <= day] for c in planner.POOL}
    dates = sorted({b["date"] for rows in data.values() for b in rows})
    labels = dict(candidate=METHODS[method], ridge="岭回归", shrink="收缩模型", equal="等权基准")
    cache = {}

    def decide(hist, quotes, accounts, date):
        signals = _signals(hist, quotes, date, cache, method)
        plans = {k: _plan(signals, a, date, method if k == "candidate" else k)
                 for k, a in accounts.items()}
        return [dict(code=c, targets={k:p["items"][i]["target"] for k, p in plans.items()})
                for i, c in enumerate(planner.POOL)]

    windows = []
    count = min(4, max(0, len(dates)-MIN_BARS) // PERIOD)
    for i in reversed(range(count)):
        end = dates[-1-i*PERIOD]
        result = replay(data, {}, end, decide, window=PERIOD, labels=labels)
        strategies = {}
        for s in result["strategies"]:
            key = s["id"]
            fills = result["accounts"][key]["fills"]
            gross = sum(f["qty"]*f["price"] for f in fills)
            strategies[key] = {field:s[field] for field in
                               ("return_pct", "max_drawdown_pct", "trades", "fees", "skipped")}
            strategies[key]["turnover_pct"] = round(100*gross/result["initial"], 4)
        windows.append(dict(start=result["start"], end=end, days=result["days"], strategies=strategies))
    return dict(version=BENCH_VERSION, method=method, date=day, windows=windows, **_compare(windows))
