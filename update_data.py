import datetime
import json
import os
import random
import sys
import time
from zoneinfo import ZoneInfo

import akshare as ak
import numpy as np
import pandas as pd

# ================= 基础配置 =================
STOCK_CODE = "688256"
STOCK_NAME = "寒武纪"
INDEX_CODE = "000688"  # 科创50指数
INDEX_NAME = "科创50"
OUTPUT_PATH = "data.json"
TZ_CN = ZoneInfo("Asia/Shanghai")
MAX_RETRIES = 3
# ============================================


def retry_call(func, *args, **kwargs):
    """带随机延迟和重试的封装，规避东方财富限流"""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(random.uniform(3, 8))
            df = func(*args, **kwargs)
            if df is not None and len(df) > 0:
                return df
            raise ValueError("返回数据为空")
        except Exception as e:
            last_err = e
            wait_sec = attempt * 20
            print(f"[警告] 第 {attempt}/{MAX_RETRIES} 次拉取失败: {e}，{wait_sec}s 后重试...")
            time.sleep(wait_sec)
    raise RuntimeError(f"连续 {MAX_RETRIES} 次拉取失败: {last_err}")


def is_a_share_trading_day(today_str: str) -> bool:
    """通过新浪交易日历校验今天是否为 A 股交易日"""
    try:
        cal = retry_call(ak.tool_trade_date_hist_sina)
        dates = set(cal["trade_date"].astype(str).tolist())
        return today_str in dates
    except Exception as e:
        print(f"[警告] 交易日历获取失败，退化为工作日判断: {e}")
        return datetime.datetime.now(TZ_CN).weekday() < 5


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd = (dif - dea) * 2
    return dif, dea, macd


def calc_kdj(df: pd.DataFrame, n=9, m1=3, m2=3):
    low_n = df["最低"].rolling(n, min_periods=1).min()
    high_n = df["最高"].rolling(n, min_periods=1).max()
    rsv = (df["收盘"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    rsv = rsv.fillna(50.0)
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def fetch_market_data():
    now_cn = datetime.datetime.now(TZ_CN)
    end_date = now_cn.strftime("%Y%m%d")
    start_date = (now_cn - datetime.timedelta(days=180)).strftime("%Y%m%d")

    # 1. 个股日线（腾讯接口，对海外节点友好）
    daily = retry_call(
        ak.stock_zh_a_hist_tx,
        symbol="sh" + STOCK_CODE,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    daily = daily.rename(columns={
        "date": "日期", "open": "开盘", "close": "收盘",
        "high": "最高", "low": "最低", "amount": "成交量",
    })
    for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
        daily[col] = pd.to_numeric(daily[col], errors="coerce")
    daily["成交额"] = 0
    daily["涨跌幅"] = daily["收盘"].pct_change() * 100
    daily["换手率"] = 0

    # 2. 个股 60 分钟线（新浪接口需带 sh 前缀，失败时降级为 None）
    min60 = None
    try:
        min60 = retry_call(
            ak.stock_zh_a_hist_min_sina,
            symbol="sh" + STOCK_CODE,
            period="60",
        )
        min60 = min60.rename(columns={"day": "日期", "open": "开盘", "close": "收盘", "high": "最高", "low": "最低", "volume": "成交量"})
        for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
            min60[col] = pd.to_numeric(min60[col], errors="coerce")
        min60["成交额"] = 0
    except Exception as e:
        print(f"[警告] 60分钟线拉取失败，将使用日线指标兜底: {e}")

    # 3. 科创50指数日线（腾讯接口）
    index_df = retry_call(
        getattr(ak, "index_zh_daily_tx", None) or ak.stock_zh_index_daily_tx,
        symbol="sh" + INDEX_CODE,
        start_date=(now_cn - datetime.timedelta(days=30)).strftime("%Y%m%d"),
        end_date=end_date,
    )
    index_df = index_df.rename(columns={"date": "日期", "close": "收盘"})
    index_df["收盘"] = pd.to_numeric(index_df["收盘"], errors="coerce")
    index_df["涨跌幅"] = index_df["收盘"].pct_change() * 100

    return daily, min60, index_df


def evaluate_checklist(daily: pd.DataFrame, min60: pd.DataFrame, index_df: pd.DataFrame) -> dict:
    now_cn = datetime.datetime.now(TZ_CN)

    # --- 日线指标 ---
    close = daily["收盘"]
    daily["MA5"] = close.rolling(5).mean()
    daily["MA10"] = close.rolling(10).mean()
    daily["MA20"] = close.rolling(20).mean()
    daily["MA60"] = close.rolling(60).mean()
    daily["BOLL_STD"] = close.rolling(20).std()
    daily["BOLL_MID"] = daily["MA20"]
    daily["BOLL_UPPER"] = daily["MA20"] + 2 * daily["BOLL_STD"]
    daily["BOLL_LOWER"] = daily["MA20"] - 2 * daily["BOLL_STD"]
    daily["RSI14"] = calc_rsi(close, 14)
    daily["DIF"], daily["DEA"], daily["MACD"] = calc_macd(close)
    daily["VOL_MA5"] = daily["成交量"].rolling(5).mean()

    latest = daily.iloc[-1]

    price = float(latest["收盘"])
    pct_chg = float(latest["涨跌幅"])
    ma5 = float(latest["MA5"])
    ma10 = float(latest["MA10"])
    ma20 = float(latest["MA20"])
    ma60 = float(latest["MA60"])
    rsi_daily = float(latest["RSI14"])
    macd_val = float(latest["MACD"])
    vol = float(latest["成交量"])
    vol_ma5 = float(latest["VOL_MA5"])
    vol_ratio = vol / vol_ma5 if vol_ma5 > 0 else 1
    amount_yi = float(latest["成交额"]) / 1e8
    turnover = float(latest["换手率"])
    vwap = 0

    # --- 60分钟指标 ---
    if min60 is not None and len(min60) > 0:
        min60["RSI14"] = calc_rsi(min60["收盘"], 14)
        min60["K"], min60["D"], min60["J"] = calc_kdj(min60)
        m_now = min60.iloc[-1]
        rsi_60 = float(m_now["RSI14"])
    else:
        rsi_60 = rsi_daily

    # --- 指数 ---
    idx_latest = index_df.iloc[-1]
    idx_close = float(idx_latest["收盘"])
    idx_pct = float(idx_latest["涨跌幅"])

    # --- 逻辑判断 (Checklist) ---
    checks = []
    stop_loss = ma20 * 0.95
    resistance_high = float(latest["BOLL_UPPER"])

    # 1. 均线 (MA)
    ma_status = "pass" if price > ma5 and ma5 > ma20 else "fail"
    ma_desc = "多头排列" if ma_status == "pass" else "均线空头或缠绕"
    checks.append({"key": "ma", "title": "均线多头", "indicator": "MA5/MA20", "status": ma_status, "statusLabel": "强" if ma_status == "pass" else "弱", "metric": f"{price:.2f}", "detail": ma_desc})

    # 2. 布林带
    boll_status = "pass" if price < float(latest["BOLL_UPPER"]) else "fail"
    checks.append({"key": "boll", "title": "布林通道", "indicator": "BOLL上轨", "status": boll_status, "statusLabel": "安全" if boll_status == "pass" else "超买", "metric": f"{price:.2f}", "detail": f"上限{resistance_high:.2f}"})

    # 3. RSI
    rsi_status = "pass" if 40 < rsi_daily < 75 else "fail"
    checks.append({"key": "rsi", "title": "RSI指标", "indicator": "RSI(14)", "status": rsi_status, "statusLabel": "正常", "metric": f"{rsi_daily:.1f}", "detail": "超买或超卖"})

    # 4. MACD
    macd_status = "pass" if macd_val > 0 else "fail"
    checks.append({"key": "macd", "title": "MACD趋势", "indicator": "MACD", "status": macd_status, "statusLabel": "多头" if macd_status == "pass" else "空头", "metric": f"{macd_val:.2f}", "detail": "金叉/死叉"})

    # 5. 量能
    vol_status = "pass" if vol_ratio > 1 else "fail"
    checks.append({"key": "vol", "title": "量能倍缩", "indicator": "成交量比", "status": vol_status, "statusLabel": "放量" if vol_status == "pass" else "缩量", "metric": f"{vol_ratio:.2f}", "detail": "量能趋势"})

    # 6. 板块共振
    s_status = "pass" if idx_pct > -0.5 else "fail"
    s_label = "跟随" if s_status == "pass" else "独立/走弱"
    s_desc = "板块表现尚可" if s_status == "pass" else "板块胜率偏低。"
    checks.append({
        "key": "sector",
        "title": "板块共振",
        "indicator": f"{INDEX_NAME}指数",
        "status": s_status,
        "statusLabel": s_label,
        "metric": f"{idx_close:.2f} ({idx_pct:+.2f}%)",
        "detail": s_desc,
    })

    # ================= 综合结论 =================
    pass_cnt = sum(1 for c in checks if c["status"] == "pass")
    fail_cnt = sum(1 for c in checks if c["status"] == "fail")

    if pass_cnt >= 5 and fail_cnt == 0:
        verdict_level = "buy_ready"
        verdict_title = "触发回踩低吸观察买点"
        verdict_summary = f"六维指标中有 {pass_cnt} 项达标且无硬伤，已进入高胜率右侧企稳区间，可按预设止损({stop_loss:.2f}元)分批规划。"
    elif fail_cnt >= 2:
        verdict_level = "wait"
        verdict_title = "暂不满足买点条件，继续观望"
        verdict_summary = f"存在 {fail_cnt} 项关键指标未达标，短线结构或板块环境偏弱，建议耐心等待企稳信号。"
    else:
        verdict_level = "watch"
        verdict_title = "处于临界观察位，等待尾盘/次日确认"
        verdict_summary = f"当前 {pass_cnt}/6 项达标，价格已接近关键支撑区，但动量或板块共振仍待进一步确认。"

    return {
        "updatedAt": now_cn.strftime("%Y-%m-%d %H:%M:%S CST"),
        "tradeDate": str(latest["日期"]),
        "stock": {
            "code": f"{STOCK_CODE}.SH",
            "name": STOCK_NAME,
            "price": round(price, 2),
            "pctChange": round(pct_chg, 2),
            "vwap": round(vwap, 2),
            "turnover": round(turnover, 2),
            "amountYi": round(amount_yi, 2),
        },
        "levels": {
            "stopLoss": round(stop_loss, 2),
            "ma60": round(ma60, 2),
            "ma20": round(ma20, 2),
            "ma10": round(ma10, 2),
            "ma5": round(ma5, 2),
            "resistance": round(resistance_high, 2),
        },
        "indicators": {
            "rsiDaily": round(rsi_daily, 2),
            "rsi60m": round(rsi_60, 2),
            "macd": round(macd_val, 2),
            "volRatio": round(vol_ratio, 2),
            "indexPct": round(idx_pct, 2),
        },
        "verdict": {
            "level": verdict_level,
            "title": verdict_title,
            "summary": verdict_summary,
            "passCount": pass_cnt,
            "totalCount": len(checks),
        },
        "checks": checks,
    }


def main():
    now_cn = datetime.datetime.now(TZ_CN)
    today_str = now_cn.strftime("%Y-%m-%d")
    force_run = os.getenv("FORCE_RUN", "false").lower() == "true"

    if not force_run and not is_a_share_trading_day(today_str):
        print(f"[跳过] {today_str} 非 A 股交易日，保留现有 {OUTPUT_PATH}。")
        sys.exit(0)

    print(f"[开始] 正在拉取 {STOCK_NAME}({STOCK_CODE}) 与 {INDEX_NAME} 行情数据...")
    daily, min60, index_df = fetch_market_data()
    result = evaluate_checklist(daily, min60, index_df)

    # 原子写入
    tmp_path = f"{OUTPUT_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, OUTPUT_PATH)
    print(f"[完成] 已更新 {OUTPUT_PATH}，当前价: {result['stock']['price']}，结论: {result['verdict']['title']}")


if __name__ == "__main__":
    main()
