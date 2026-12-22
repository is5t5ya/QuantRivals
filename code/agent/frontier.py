"""把来源记录和本机实验分开。外部文本不能传入仓位规则或触发下单。"""
from datetime import date
from pathlib import Path
import logging
from agent import bench
from agent.forward import may_freeze
from agent.research import data_for, fingerprint
from agent.shadow import version
from core.files import load, dump


# 页面展示代码实际使用的规则。研究摘要中的示例参数不作为实验参数。
RULES = {
    "ewma20": ("用指数加权波动率缩仓，能否降低回撤并改善扣费收益？",
               "取信号日前 160 个收盘收益率的平方，按 20 日半衰期加权平均后开方。"
               "超过 1% 时单股预算乘以 1% 除以该估计值，否则不放大。原评分和 4% 波动上限仍含信号日。"),
    "vma50": ("仅在收盘价高于 50 日均线时允许持仓，能否改善岭回归组合的扣费收益？",
              "取含当日在内最近 50 根日线的收盘价算术均值。收盘价等于或低于均值时目标为零，高于时仍须通过原评分和风控。"),
    "buffer": ("续持时放宽退出门槛，能否减少换手，并在扣费后跑赢原策略？",
               "新买入要求分值高于 10 bp。已持有的股票在 0 至 10 bp 之间优先保留且不增仓，降至 0 bp 或以下退出。"),
    "vol_scale": ("在波动较大时缩小持仓，能否控制回撤并改善扣费收益？",
                  "近 20 日的日收益波动率超过 1% 时，单股预算乘以 1% 除以该波动率。低波动时不加杠杆。"),
    "trend": ("增加趋势和成交量确认后，能否减少无效交易并改善扣费收益？",
              "只接受近 20 日动量、上涨日减下跌日的成交量差同时为正的标的。"),
    "ensemble": ("将预测向历史均值收缩一半，能否减少噪声交易并改善扣费收益？",
                 "将同股训练均值与岭回归预测各取一半，沿用原组合规则。"),
}


def root(home):
    return Path(home)/"runs"/"cn"/"frontier"


def publish(home, study, now):
    """一个研究日只登记一个假设。同一方法与数据只计算一次，收盘后可追加新数据。"""
    folder = root(home)
    day = study["day"]
    if date.fromisoformat(day).isoformat() != day or day > now.date().isoformat():
        raise ValueError("无效的研究日期")
    method = study["method"]
    if method != "defer" and method not in bench.METHODS:
        raise ValueError("方法不在本地实验库")
    latest = max((f.stem for f in (Path(home)/"data"/"snapshots").glob("????-??-??.json")
                  if f.stem <= now.date().isoformat()), default=None)
    record = dict(study, name=bench.METHODS.get(method,"暂未实现"), status="defer",
                  checked_at=now.isoformat(" ",timespec="seconds"), signal_day=latest, evaluation=None)
    if method != "defer":
        if method in RULES:
            record["hypothesis"], record["adaptation"] = RULES[method]
        record["status"] = "waiting"
        if latest:
            series, _ = data_for(home, latest)
            digest, key = fingerprint(series), version(method)
            path = folder/"evaluations"/key/(digest+".json")
            result = load(path, None)
            cached = result is not None
            if not cached:
                result = bench.evaluate(series, latest, method)
                dump(path, result)
            record.update(input_sha256=digest, version=key, evaluation=result, reused=cached)
            record["status"] = "recorded" if result["windows"] else "waiting"
            if result["eligible"] and not may_freeze(latest,now):
                record["status"] = "postponed"
            elif result["eligible"]:
                record["status"] = "eligible"
                # 仅允许进入同起点、不同账本的前瞻试验，不改写已生效的版本或登记日期。
                path = folder/"approved"/(method+".json")
                old = load(path, {})
                if old.get("version") != key:
                    dump(path, dict(method=method,version=key,signal_day=latest,eligible=True,
                                    approved_at=record["checked_at"],study_day=day,input_sha256=digest))
    dump(folder/"daily"/day/((latest or "waiting")+".json"), record)
    dump(folder/"latest.json", record)
    dump(folder/"status.json", dict(day=day, error=""))
    return record


def view(home, shadow):
    folder = root(home)
    try:
        latest = load(folder/"latest.json",None)
        error = load(folder/"status.json",{}).get("error","")
        return dict(latest=latest, shadow=shadow.view(), error=error)
    except (OSError, ValueError, AttributeError):
        logging.exception("无法读取量化调研记录")
        return dict(latest=None, shadow=[], error="调研记录暂时无法读取")
