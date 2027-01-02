"""美股固定样本。收盘量价基线、带证据的多空评议与次日开盘历史实验。"""
from datetime import datetime
import math
from random import Random
from statistics import correlation

from agent import planner
from agent.validation import WINDOW, MIN_BARS
from core import us_book as cash
from markets import us_calendar as cal
from markets.us_symbols import ISSUERS, POOL, SYMBOLS

VERSION = "us-v1"
LIVE = {"rivals": "多空评议", "ridge": "纯量价", "equal": "同池等权", "SPY": "标普 500 · SPY", "QQQ": "纳指 100 · QQQ"}
TESTS = {"shrink": "四分之一收缩", "buffer": "持仓缓冲", "vol_scale": "逆波动降仓",
         "trend": "中期量价趋势", "ensemble": "均值与岭回归等权"}
HISTORY = {k: v for k, v in LIVE.items() if k != "rivals"} | TESTS
LENGTH = 480
DAYS = 240


def session_dates(day):
    if not cal.trading(day):
        raise ValueError("非美股交易日")
    dates = [day]
    for _ in range(LENGTH - 1):
        dates.append(cal.shift(dates[-1], -1))
    return dates[::-1]


def closed_rows(k, raw, dates):
    """只接受已收线且交易日连续的单一标的，不跨日复用未完成的资料。"""
    rows = [x for x in raw if x["date"] <= dates[-1] and not x.get("provisional")][-LENGTH:]
    if [x["date"] for x in rows] != dates:
        raise ValueError(k + " 日线缺失、未收线或交易日不一致")
    if any(not (x["volume"] > 0 and 0 < x["low"] <= min(x["open"], x["close"])
                <= max(x["open"], x["close"]) <= x["high"] < math.inf) for x in rows):
        raise ValueError(k + " 存在无效价格或成交量")
    if any(abs(b["open"] / a["close"] - 1) > .45 for a, b in zip(rows, rows[1:])):
        raise ValueError(k + " 异常跳空，需核对公司行动")
    return rows


def panel(series, day):
    dates = session_dates(day)
    return {k:closed_rows(k, series.get(k, ()), dates) for k in SYMBOLS}


def _signed_volume(rows, t):
    return sum(b["volume"]*((b["close"] > a["close"])-(b["close"] < a["close"]))
               for a,b in zip(rows[t-20:t], rows[t-19:t+1]))


def signals(series, t, cache):
    """价格特征最晚到 t，最后一个训练标签使用 t−1 和 t 两次开盘。"""
    if t < MIN_BARS - 1:
        raise ValueError("训练窗口不足")
    result = {}
    for k in POOL:
        rows = series[k]
        x = cache.setdefault(k, {})
        start = t - WINDOW - 1
        for i in range(start, t+1):
            if i not in x:
                x[i] = planner.features(rows[:i+1], i)
        ys = [rows[i+2]["open"]/rows[i+1]["open"]-1 for i in range(start, t-1)]
        model = planner.fit([x[i] for i in range(start, t-1)], ys, x[t])
        flow = _signed_volume(rows, t)
        strongest = sorted(range(len(model.contributions)), key=lambda i: -abs(model.contributions[i]))[:2]
        result[k] = dict(code=k, name=SYMBOLS[k], sector=ISSUERS[k][1], price=rows[t]["close"],
                         score=model.predict_bp(), mean=model.intercept*10000,
                         shrink=model.predict_bp(.25), ensemble=model.predict_bp(.5),
                         vol=round(x[t][4]*100, 3), trend=x[t][2] > 0 and flow > 0,
                         drivers=[dict(name=planner.FACTORS[i], bp=round(model.contributions[i]*10000, 2))
                                  for i in strongest])
    return result


def debate(signal, evidence, frozen_at):
    """正方给出持有依据，反方可质询。独立资料只影响风险预算，不改写量价预测。"""
    limit = datetime.fromisoformat(frozen_at)
    stock = evidence["assets"][signal["code"]]
    items = {"财报": stock["finance"], "新闻": stock["news"], "利率": evidence["macro"]}
    bull, bear, missing = [], [], []
    name = f"量价预测 {signal['score']:+.2f} bp"
    (bull if signal["score"] > 10 else bear).append(name)
    net = 0
    for label, item in items.items():
        observed = datetime.fromisoformat(item["observed"])
        publications = [r["published"] for r in item.get("items", [])]
        if item.get("published"):
            publications.append(item["published"])
        if observed > limit or any(datetime.fromisoformat(ts) > observed for ts in publications):
            raise ValueError("资料发布时间或观察时间晚于冻结时点")
        if item.get("missing"):
            missing.append(label)
            continue
        vote = item["vote"]
        net += vote
        if vote:
            reason = {"财报": "季度净利润改善" if vote > 0 else "季度净利润下降或亏损",
                      "新闻": "标题偏正面" if vote > 0 else "标题偏负面",
                      "利率": "10 年期美债收益率 20 期上升至少 25 bp"}[label]
            (bull if vote > 0 else bear).append(reason)
    if signal["vol"] > 4:
        bear.append("近期波动超过上限")
    factor = 0 if net <= -2 else .5 if net < 0 or len(missing) >= 2 else 1.
    verdict = {0: "净反对票至少两票，否决", .5: "净反对一票或资料不足，预算减半",
               1.: "未触发额外降仓"}[factor]
    return dict(bull=bull, bear=bear, missing=missing, net=net, factor=factor, verdict=verdict)


def allocate(method, scores, book, prices, reviews=None):
    """纯量价和多空评议采用相同候选顺序与限额，评议只能缩减对应标的。"""
    total = cash.balance(book, prices)
    size, reasons = {}, {}
    if method in ("SPY", "QQQ", "equal"):
        if book["count"]:
            return {k:p["qty"] for k, p in book["positions"].items()}, reasons
        keys = POOL if method == "equal" else [method]
        budget = total * .8 / len(keys) if method == "equal" else total / (1 + cash.COST_BP/10000)
        return {k:int(budget // cash.cents(prices[k])) for k in keys}, reasons
    if method not in ("rivals", "ridge", *TESTS):
        raise ValueError("未知的美股方法")
    held = book["positions"]
    field = method if method in ("shrink", "ensemble") else "score"
    priority = sorted(POOL, key=lambda k: (method=="buffer" and k not in held, -scores[k][field], k))
    sectors = {}
    slots = 0
    for k in priority:
        s = scores[k]
        keep = method == "buffer" and k in held
        if s[field] <= (0 if keep else 10):
            reason = "量价预测未过门槛"
        elif s["vol"] > 4:
            reason = "20 日波动率超过 4%"
        elif method == "trend" and not s["trend"]:
            reason = "趋势和量差未同时为正"
        elif slots >= 4:
            reason = "已选满四个候选"
        elif sectors.get(s["sector"], 0) >= 2:
            reason = "行业名额已满"
        else:
            slots += 1
            sectors[s["sector"]] = sectors.get(s["sector"], 0)+1
            factor = 1.
            if method == "rivals":
                factor = reviews[k]["factor"]
            if method == "vol_scale" and s["vol"] > 1:
                factor = 1./s["vol"]
            qty = int(total*.2*factor // cash.cents(prices[k]))
            if keep and s[field] <= 10:
                qty = min(held[k]["qty"], qty)
            if qty:
                size[k] = qty
            reason = f"入选，目标预算 {20*factor:g}%" if factor else "评议否决，不递补"
        reasons[k] = reason
    return size, reasons


def plan(series, books, evidence, frozen_at):
    t = len(series["SPY"])-1
    day = series["SPY"][t]["date"]
    if (day != evidence["day"] or evidence["macro"].get("day", day) > day
            or datetime.fromisoformat(evidence["at"]) > datetime.fromisoformat(frozen_at)):
        raise ValueError("研究资料与决策时点不匹配")
    prices = {k:rows[t]["close"] for k,rows in series.items()}
    scores = signals(series, t, {})
    reviews = {k:debate(s, evidence, frozen_at) for k,s in scores.items()}
    queues, targets = {}, {}
    for method in LIVE:
        target, reasons = allocate(method, scores, books[method], prices, reviews)
        targets[method] = target
        queues[method] = cash.orders(books[method], target)
        if method == "rivals":
            for k in POOL:
                reviews[k].update(reason=reasons[k], target=target.get(k,0))
    return dict(day=day, execute_on=cal.shift(day), frozen_at=frozen_at, version=VERSION,
                scores=scores, reviews=reviews, evidence=evidence, targets=targets, orders=queues)


def _activity(days):
    """按成交归因，参考 DeMiguel、Garlappi、Uppal（2009）《Optimal Versus Naive
    Diversification: How Inefficient is the 1/N Portfolio Strategy?》式 (15)。
    用成交前开盘资产归一化实际双边成交额，空交易日也计入日均值。
    """
    amounts = {"buy": 0, "sell": 0}
    fees = {"buy": 0, "sell": 0}
    turnover = []
    for day, equity, fills in days:
        gross = 0
        for fill in fills:
            amount = fill["filled"] * cash.cents(fill["price"])
            amounts[fill["side"]] += amount
            fees[fill["side"]] += cash.cents(fill["fee"])
            gross += amount
        turnover.append(gross / equity if gross else 0.)
    return dict(start=days[0][0], end=days[-1][0], days=len(days),
                buy_usd=amounts["buy"]/100, sell_usd=amounts["sell"]/100,
                buy_fees_usd=fees["buy"]/100, sell_fees_usd=fees["sell"]/100,
                daily_turnover_pct=round(100 * math.fsum(turnover) / len(days), 6))


def _position_costs(days):
    """参考 Novy-Marx 和 Velikov（2016）《A Taxonomy of Anomalies and Their
    Trading Costs》第 5 节。按成交前后是否持有，区分进出持仓和续持调仓。
    """
    groups = {key: dict(trades=0, amount=0, fees=0) for key in ("entry", "exit", "resize")}
    for before, after, fills in days:
        for fill in fills:
            if not fill["filled"]:
                continue
            k = fill["code"]
            key = "entry" if k not in before else "exit" if k not in after else "resize"
            group = groups[key]
            group["trades"] += 1
            group["amount"] += fill["filled"] * cash.cents(fill["price"])
            group["fees"] += cash.cents(fill["fee"])
    return {key: dict(trades=g["trades"], amount_usd=g["amount"]/100, fees_usd=g["fees"]/100)
            for key, g in groups.items()}


def _shortfall(fills, last, prices):
    """按美分比较冻结净委托与实际成交，未成交余量只估到执行日收盘。
    参考 Larry Harris（2015）《Trading and Electronic Markets:
    What Investment Professionals Need to Know》第 32–34 页。
    """
    gap = unfilled = fees = 0
    for fill in fills:
        k = fill["code"]
        sign = 1 if fill["side"] == "buy" else -1
        decision = cash.cents(last[k])
        gap += sign * fill["filled"] * (cash.cents(fill["price"]) - decision)
        remainder = fill["qty"] - fill["filled"]
        unfilled += sign * remainder * (cash.cents(prices[k]) - decision)
        fees += cash.cents(fill["fee"])
    return gap, unfilled, fees


def _shortfall_report(days):
    gap, unfilled, fees = map(sum, zip(*(values for _, values in days)))
    return dict(start=days[0][0], end=days[-1][0], gap_usd=gap/100,
                unfilled_usd=unfilled/100, fees_usd=fees/100,
                total_usd=(gap+unfilled+fees)/100)


def _rank_ic(scores, realized):
    """Chen 等（2026）《Trained, Frozen, or Absent: Identifying What a Quantum
    Layer Contributes to Cross-Sectional Equity Ranking》5.5 节的同日秩相关。
    """
    result = {}
    for key in ("score", "shrink"):
        pred = [s[key] for s in scores]
        result[key] = (correlation(pred, realized, method="ranked")
                       if len(set(pred)) > 1 and len(set(realized)) > 1 else None)
    return result


def _validation(days):
    """样本外 R² 按股票样本汇总，秩相关按有效日期等权。"""
    errors = [x for daily, _ in days for x in daily]
    base = math.fsum(x["mean"] for x in errors)
    result = {key:round(100*(1-math.fsum(x[key] for x in errors)/base), 4) if base else None
              for key in ("score","shrink")}
    rank_ic = {}
    for key in result:
        values = [ic[key] for _, ic in days if ic[key] is not None]
        rank_ic[key] = dict(ic=round(math.fsum(values)/len(values), 5) if values else None,
                            ic_days=len(values))
    return dict(**result, count=len(errors), rank_ic=rank_ic)


def _es95(closes, previous):
    """参考 Bongaerts、Kang、van Dijk（2020）《Conditional Volatility Targeting》表 1。
    对完整的 60 日分段或 240 日全期，取最差 5% 扣费日收益的相反数均值。
    """
    losses = []
    for _, value in closes:
        losses.append((previous - value) / previous)
        previous = value
    tail_days = len(losses) // 20
    worst = sorted(losses, reverse=True)[:tail_days]
    return dict(start=closes[0][0], end=closes[-1][0], tail_days=tail_days,
                loss_pct=round(100 * math.fsum(worst) / tail_days, 6))


def _max_drawdown(closes):
    """截至最后一次收盘的最深回撤。初始资金对应的峰值没有交易日期。"""
    peak, peak_index = cash.START, -1
    worst_loss, worst_peak = 0, cash.START
    for i, (_, value) in enumerate(closes):
        if value >= peak:
            peak, peak_index = value, i
        # 用美分交叉相乘，等深时保留首次低点。
        elif (peak - value) * worst_peak > worst_loss * peak:
            worst_loss, worst_peak = peak - value, peak
            start, trough = peak_index, i
    if not worst_loss:
        return None
    end = next((i for i in range(trough + 1, len(closes)) if closes[i][1] >= worst_peak), len(closes))
    return dict(peak=closes[start][0] if start >= 0 else None, trough=closes[trough][0],
                recovered=closes[end][0] if end < len(closes) else None,
                underwater_days=end - start - 1, depth_pct=round(100 * (1 - (worst_peak - worst_loss) / worst_peak), 4))


def _stationary_indices(n, rng):
    """平均块长 10 个交易日，连续块到末日后绕回首日。"""
    i = rng.randrange(n)
    yield i
    for _ in range(n-1):
        i = rng.randrange(n) if rng.random() < .1 else (i+1) % n
        yield i


def _reality_check(closes):
    """Sullivan、Timmermann、White（1999）《Data-Snooping, Technical Trading
    Rule Performance, and the Bootstrap》式 (4)–(6) 与附录 C。
    固定比较整组历史变体与纯量价。只在回放结束后读取扣费收盘资产。
    """
    if "ridge" not in closes or not TESTS.keys() <= closes.keys():
        return None
    dates = [day for day, _ in closes["ridge"]]
    n = len(dates)

    def returns(method):
        rows = closes[method]
        if [day for day, _ in rows] != dates:
            raise ValueError("联合检验需要相同的执行日")
        previous = cash.START
        for _, value in rows:
            yield math.log1p((value-previous)/previous)
            previous = value

    base = list(returns("ridge"))
    excess = {k: [x-y for x, y in zip(returns(k), base)] for k in TESTS}
    totals = {k: math.fsum(row) for k, row in excess.items()}
    # 所有样本等长，观测和重采样统计量同时省略 1/sqrt(n)。
    observed = max(totals.values())
    seed, repeats = 1999, 500
    rng = Random(seed)
    hits = 0
    for _ in range(repeats):
        indices = list(_stationary_indices(n, rng))
        centered = max(math.fsum(row[i] for i in indices) - totals[k]
                       for k, row in excess.items())
        hits += centered >= observed
    return dict(reference="ridge", days=n, as_of=dates[-1], seed=seed, repeats=repeats,
                mean_log_excess_bp={k: round(v*10000/n, 6) for k, v in totals.items()},
                p_value=(hits+1)/(repeats+1))


VOLUME_ENTRY_VERSION = "us-volume-entry-v1"
MSFE_VERSION = "us-inverse-msfe-v1"
STAGGER_VERSION = "us-stagger-buy-v1"
STAGGER_PHASES = {f"{STAGGER_VERSION}-{i}": i for i in range(3)}


def replay_inverse_msfe(series, day):
    """独立比较历史误差倒数加权、固定等权和纯量价。"""
    data = panel(series, day)
    result = _replay(data, ("ridge", "ensemble", MSFE_VERSION))
    result["version"] = MSFE_VERSION
    result["first_signal_day"] = data["SPY"][-DAYS-1]["date"]
    result["last_signal_day"] = data["SPY"][-2]["date"]
    return result


def _msfe_scores(series, t, scores, pending, losses):
    """Stock 和 Watson（2004）《Combination forecasts of output growth in a
    seven-country data set》式（4），不折扣。只在第二次开盘后更新逐股误差。
    """
    matured = pending.pop(t-2, {})
    pending[t] = scores
    combined, weights = {}, {}
    for k, s in scores.items():
        mean_loss, ridge_loss = losses.get(k, (0., 0.))
        if k in matured:
            rows = series[k]
            realized = (rows[t]["open"]/rows[t-1]["open"]-1)*10000
            mean_loss += (realized-matured[k]["mean"])**2
            ridge_loss += (realized-matured[k]["score"])**2
            losses[k] = mean_loss, ridge_loss
        # 同股两个模型样本数相同，约去公因子，单边零误差时也无需除零。
        total = mean_loss + ridge_loss
        weight = mean_loss / total if total else .5
        weights[k] = weight
        value = round((1-weight)*s["mean"] + weight*s["score"], 2) if total else s["ensemble"]
        combined[k] = dict(s, score=value)
    return combined, weights


def replay_staggered_buys(series, day):
    """错峰买入敏感性检验，各起点独立记账，不合并持仓或挑选赢家。

    参考 Novy-Marx 和 Velikov（2014）《A Taxonomy of Anomalies and
    their Trading Costs》表 7。将月度轮换改为交易日轮换，仅限制买入。
    """
    data = panel(series, day)
    result = _replay(data, ("ridge", *STAGGER_PHASES))
    result["version"] = STAGGER_VERSION
    result["first_signal_day"] = data["SPY"][-DAYS-1]["date"]
    result["last_signal_day"] = data["SPY"][-2]["date"]
    return result


def _high_volume(rows, t):
    """Gervais、Kaniel、Mingelgrin（2001）《The High-Volume Return Premium》图 2。
    当日成交量在近 50 日排前五，跨过第五名的并列从严排除。
    """
    if t < 49:
        raise ValueError("成交量窗口不足")
    volume = rows[t]["volume"]
    return sum(row["volume"] >= volume for row in rows[t-49:t]) < 5


def replay_volume_entry(series, day):
    """仅供离线比较。以指定收盘日截断，不注册到前瞻账户或默认历史实验。"""
    data = panel(series, day)
    if any(not math.isfinite(row["volume"]) for k in POOL for row in data[k]):
        raise ValueError("异常放量检验需要有限成交量")
    result = _replay(data, ("ridge", VOLUME_ENTRY_VERSION))
    result["version"] = VOLUME_ENTRY_VERSION
    result["first_signal_day"] = data["SPY"][-DAYS-1]["date"]
    result["last_signal_day"] = data["SPY"][-2]["date"]
    return result


TREND_OR_VERSION = "us-trend-or-v1"


def _trend_or(rows, t):
    return rows[t]["close"] / rows[t-20]["close"] - 1 > 0 or _signed_volume(rows, t) > 0


def replay_trend_or(series, day):
    """Wang、Rachev 和 Fabozzi（2026）《The Logic of Factor Portfolios:
    Boolean Rules, Interactions, and Trading Costs》表 OA.1。
    仅离线对照同一对量价条件的并集与交集，按实际成交核算换手。
    """
    data = panel(series, day)
    if any(not math.isfinite(row["volume"]) for k in POOL for row in data[k]):
        raise ValueError("趋势对照需要有限成交量")
    result = _replay(data, ("ridge", "trend", TREND_OR_VERSION))
    result["version"] = TREND_OR_VERSION
    result["first_signal_day"] = data["SPY"][-DAYS-1]["date"]
    result["last_signal_day"] = data["SPY"][-2]["date"]
    return result


def replay(series):
    """连续 240 次开盘。历史没有当时已知的财报、新闻与利率快照，禁止模拟多空评议。"""
    return _replay(series, HISTORY)


PREFIX_AUDIT_VERSION = "us-prefix-audit-v1"


def replay_prefix_audit(series, day):
    """参考 Zhang 等（2026）《When Alpha Disappears: A One-Switch Benchmark
    for Decision-Time Leakage in Financial Backtests》的配对检验思路。
    只改变信号函数可见的日线范围，首个不一致日停止，不执行可疑订单。
    """
    data = panel(series, day)
    report = _replay(data, ("ridge", "buffer"), audit_prefix=True)
    report.update(version=PREFIX_AUDIT_VERSION, first_signal_day=data["SPY"][-DAYS-1]["date"],
                  last_signal_day=data["SPY"][-2]["date"])
    return report


def _replay(series, methods, *, audit_prefix=False):
    n = len(series["SPY"])
    first = n-DAYS-1
    books = {m:cash.new() for m in methods}
    activity = {m:[] for m in books}
    transitions = {m:[] for m in books}
    shortfalls = {m:[] for m in books}
    pnl = {m:[] for m in books}
    closes = {m:[] for m in books}
    cache, curve = {}, []
    prefix_cache = {}
    pending, losses, weight_history = {}, {}, []
    error_windows = [[] for _ in range(0, DAYS, 60)]
    for t in range(first, n-1):
        scores = signals(series, t, cache)
        last = {k:v[t]["close"] for k,v in series.items()}
        if audit_prefix:
            prefix = {k:rows[:t+1] for k,rows in series.items()}
            checked = signals(prefix, t, prefix_cache)
            signal_day = prefix["SPY"][-1]["date"]
            if scores != checked:
                raise ValueError(f"{signal_day} 截断重算信号不一致")
            expected = {}
            for m, book in books.items():
                quantities, _ = allocate(m, checked, book, last)
                expected[m] = cash.orders(book, quantities)
        bars = {k:v[t+1] for k,v in series.items()}
        day = bars["SPY"]["date"]
        opens = {k:b["open"] for k,b in bars.items()}
        prices = {k:b["close"] for k,b in bars.items()}
        point = {"day": day}
        for m, book in books.items():
            if m == TREND_OR_VERSION:
                # 在行业与持股名额分配前替换趋势条件，保留原对照分数。
                union = {k:dict(s, trend=_trend_or(series[k], t)) for k,s in scores.items()}
                target, _ = allocate("trend", union, book, last)
            elif m == MSFE_VERSION:
                combined, weights = _msfe_scores(series, t, scores, pending, losses)
                weight_history.append(dict(signal_day=series["SPY"][t]["date"], ridge=weights))
                target, _ = allocate("ridge", combined, book, last)
            elif m in STAGGER_PHASES:
                target, _ = allocate("ridge", scores, book, last)
                # 非买入日只可减仓或退出。未买入的目标不顺延。
                if (t-first) % 3 != STAGGER_PHASES[m]:
                    held = book["positions"]
                    target = {k:min(q, held[k]["qty"]) for k,q in target.items() if k in held}
            elif m == VOLUME_ENTRY_VERSION:
                target, _ = allocate("ridge", scores, book, last)
                # 只过滤新建仓，不递补。续持、调仓和退出仍由本账的纯量价目标决定。
                target = {k:q for k,q in target.items()
                          if k in book["positions"] or _high_volume(series[k], t)}
            else:
                target, _ = allocate(m, scores, book, last)
            equity = cash.balance(book, opens)
            overnight = equity - book["close"]
            before = set(book["positions"])
            orders = cash.orders(book, target)
            if audit_prefix and orders != expected[m]:
                raise ValueError(f"{signal_day} {m} 截断重算委托不一致")
            fills = cash.execute(book, day, orders, bars)
            transitions[m].append((before, set(book["positions"]), fills))
            after_open = cash.balance(book, opens)
            activity[m].append((day, equity, fills))
            point[m] = cash.mark(book, day, prices)
            shortfalls[m].append((day, _shortfall(fills, last, prices)))
            closes[m].append((day, book["close"]))
            pnl[m].append((overnight, book["close"] - after_open, book["close"] - book["prior"]))
        curve.append(point)
        if t+2 < n:
            # 第二次开盘才可核验收益，跨段标签归入下一段。
            window = error_windows[(t+2 - (first+1)) // 60]
            realized = [(series[k][t+2]["open"]/bars[k]["open"]-1)*10000 for k in scores]
            errors = [{key:(r-s[key])**2 for key in ("mean","score","shrink")}
                      for s, r in zip(scores.values(), realized)]
            window.append((errors, _rank_ic(scores.values(), realized)))
    validation = _validation([x for group in error_windows for x in group])
    validation["reality_check"] = _reality_check(closes)
    validation["windows"] = [
        dict(start=curve[i]["day"], end=curve[i+59]["day"], **_validation(group))
        for i, group in zip(range(0, DAYS, 60), error_windows)]
    results = {}
    for m, book in books.items():
        data = cash.snapshot(book, prices, day)
        if m == MSFE_VERSION:
            data["weights"] = weight_history
        data.pop("positions")
        data["windows"] = []
        data["first_day_activity"] = _activity(activity[m][:1])
        data["activity_windows"] = []
        data["position_costs"] = _position_costs(transitions[m])
        data["shortfall"] = _shortfall_report(shortfalls[m])
        data["shortfall_windows"] = []
        data["pnl_windows"] = []
        data["es95"] = _es95(closes[m], cash.START)
        data["es95_windows"] = []
        data["drawdown_to_date"] = []
        for i in range(0, DAYS, 60):
            previous = closes[m][i-1][1] if i else cash.START
            data["es95_windows"].append(_es95(closes[m][i:i+60], previous))
            data["drawdown_to_date"].append(dict(as_of=curve[i+59]["day"],
                                                 episode=_max_drawdown(closes[m][:i+60])))
            window = _activity(activity[m][i:i+60])
            window["position_costs"] = _position_costs(transitions[m][i:i+60])
            data["activity_windows"].append(window)
            data["shortfall_windows"].append(_shortfall_report(shortfalls[m][i:i+60]))
            overnight, intraday, net = map(sum, zip(*pnl[m][i:i+60]))
            data["pnl_windows"].append(dict(start=curve[i]["day"], end=curve[i+59]["day"],
                                            overnight_usd=overnight/100, intraday_usd=intraday/100,
                                            net_usd=net/100))
            current = curve[i+59][m]
            prev = curve[i-1][m] if i else 0
            data["windows"].append(round(100*((100+current)/(100+prev)-1), 3))
        results[m] = data
    return dict(start=curve[0]["day"], end=curve[-1]["day"], days=DAYS, metrics=results,
                validation=validation, curve=curve)
