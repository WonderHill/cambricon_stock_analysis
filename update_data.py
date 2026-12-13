import datetime
import json
import os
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
    """带指数退避的重试封装，应对海外节点访问国内数据源偶发超时"""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = func(*args, **kwargs)
            if df is not None and len(df) > 0:
                return df
            raise ValueError("返回数据为空")
        except Exception as e:
            last_err = e
            wait_sec = attempt * 5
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

    # 1. 个股日线（前复权）
    daily = retry_call(
        getattr(ak, "stock_zh_a_hist_em", None) or ak.stock_zh_a_hist,
        symbol=STOCK_CODE,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    for col in ["开盘", "收盘", "最高", "最低", "成交量", "成交额", "涨跌幅", "换手率"]:
        daily[col] = pd.to_numeric(daily[col], errors="coerce")

    # 2. 个股 60 分钟线
    min60 = retry_call(
        ak.stock_zh_a_hist_min_em,
        symbol=STOCK_CODE,
        period="60",
        adjust="qfq",
    )
    for col in ["开盘", "收盘", "最高", "最低", "成交量", "成交额"]:
        min60[col] = pd.to_numeric(min60[col], errors="coerce")

    # 3. 科创50指数日线
    idx_start = (now_cn - datetime.timedelta(days=30)).strftime("%Y%m%d")
    index_df = retry_call(
        ak.index_zh_a_hist,
        symbol=INDEX_CODE,
        period="daily",
        start_date=idx_start,
        end_date=end_date,
    )
    index_df["收盘"] = pd.to_numeric(index_df["收盘"], errors="coerce")
    index_df["涨跌幅"] = pd.to_numeric(index_df["涨跌幅"], errors="coerce")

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
    prev = daily.iloc[-2]

    price = float(latest["收盘"])
    pct_chg = float(latest["涨跌幅"])
    ma5 = float(latest["MA5"])
    ma10 = float(latest["MA10"])
    ma20 = float(latest["MA20"])
    ma20_prev = float(prev["MA20"])
    ma60 = float(latest["MA60"])
    boll_mid = float(latest["BOLL_MID"])
    rsi_daily = float(latest["RSI14"])
    macd_val = float(latest["MACD"])
    dif_val = float(latest["DIF"])
    vol_today = float(latest["成交量"])  # 单位：手
    vol_ma5 = float(latest["VOL_MA5"])
    vol_ratio = vol_today / vol_ma5 if vol_ma5 > 0 else 1.0
    turnover = float(latest["换手率"])
    amount_yi = float(latest["成交额"]) / 1e8

    # 当日近似分时均价线 VWAP = 成交额(元) / (成交量(手) * 100)
    vwap = float(latest["成交额"]) / (vol_today * 100) if vol_today > 0 else price
    above_vwap = price >= vwap

    # 近期支撑/阻力参考
    recent_20 = daily.tail(20)
    support_low = float(recent_20["最低"].min())
    resistance_high = float(recent_20["最高"].max())
    stop_loss = round(min(support_low, ma60) * 0.995, 2)

    # --- 60 分钟动量指标 ---
    min60["RSI14"] = calc_rsi(min60["收盘"], 14)
    min60["K"], min60["D"], min60["J"] = calc_kdj(min60)
    m_now = min60.iloc[-1]
    m_prev = min60.iloc[-2]
    rsi_60 = float(m_now["RSI14"])
    rsi_60_prev = float(m_prev["RSI14"])
    kdj_golden = (m_prev["K"] <= m_prev["D"]) and (m_now["K"] > m_now["D"])
    rsi_turn_up = (40 <= rsi_60 <= 58) and (rsi_60 > rsi_60_prev)

    # --- 科创50指数 ---
    idx_latest = index_df.iloc[-1]
    idx_close = float(idx_latest["收盘"])
    idx_pct = float(idx_latest["涨跌幅"])

    # ================= 六维规则判定（回踩低吸型） =================
    checks = []

    # 1. 趋势过滤
    ma20_up = ma20 >= ma20_prev
    if price >= ma20 and ma20_up and dif_val > 0:
        t_status, t_label = "pass", "达标"
        t_desc = f"站稳 MA20({ma20:.2f}) 且均线向上，DIF({dif_val:.2f})位于零轴上方。"
    elif price >= ma20 * 0.985 and ma20_up:
        t_status, t_label = "warn", "半达标"
        t_desc = f"位于 MA20({ma20:.2f}) 临界区，MACD 柱为 {macd_val:.2f}，中期趋势尚在但短线仍需消化。"
    else:
        t_status, t_label = "fail", "未达标"
        t_desc = f"已跌破 MA20({ma20:.2f}) 或均线拐头向下，警惕波段趋势转弱。"
    checks.append({
        "key": "trend",
        "title": "趋势过滤",
        "indicator": "日线 MA20 + MACD",
        "status": t_status,
        "statusLabel": t_label,
        "metric": f"MA20: {ma20:.2f} / MACD: {macd_val:.2f}",
        "detail": t_desc,
    })

    # 2. 价格位置
    dist_ma20 = (price - boll_mid) / boll_mid
    if -0.02 <= dist_ma20 <= 0.035 and price >= ma60:
        p_status, p_label = "pass", "符合回踩位"
        p_desc = f"紧贴布林中轨({boll_mid:.2f})，下方 MA60({ma60:.2f}) 提供二次支撑，盈亏比合适。"
    elif dist_ma20 > 0.035:
        p_status, p_label = "warn", "偏离均线"
        p_desc = f"距 MA20({boll_mid:.2f}) 偏离 {dist_ma20*100:.1f}%，追高性价比下降。"
    else:
        p_status, p_label = "fail", "跌破支撑"
        p_desc = f"价格已下破布林中轨({boll_mid:.2f})及主要支撑区，暂不宜急于抄底。"
    checks.append({
        "key": "position",
        "title": "价格位置",
        "indicator": "日线 BOLL / 均线",
        "status": p_status,
        "statusLabel": p_label,
        "metric": f"中轨: {boll_mid:.2f} / MA60: {ma60:.2f}",
        "detail": p_desc,
    })

    # 3. 动量拐点
    if rsi_turn_up or (kdj_golden and float(m_now["J"]) < 50):
        m_status, m_label = "pass", "拐点显现"
        m_desc = f"60分钟 RSI({rsi_60:.1f}) 企稳拐头" + ("，且 KDJ 低位金叉。" if kdj_golden else "，短线动能回暖。")
    elif 38 <= rsi_60 <= 55:
        m_status, m_label = "warn", "待确认"
        m_desc = f"日线 RSI={rsi_daily:.1f}，60分钟 RSI={rsi_60:.1f}（前值 {rsi_60_prev:.1f}），落入低吸备选区但拐点未明。"
    else:
        m_status, m_label = "fail", "未达标"
        m_desc = f"60分钟 RSI={rsi_60:.1f}，处于过热或单边弱势区，暂不具备低吸拐点。"
    checks.append({
        "key": "momentum",
        "title": "动量拐点",
        "indicator": "60分钟 RSI(14) / KDJ",
        "status": m_status,
        "statusLabel": m_label,
        "metric": f"60m RSI: {rsi_60:.1f} / 日RSI: {rsi_daily:.1f}",
        "detail": m_desc,
    })

    # 4. 量能确认
    if 0.65 <= vol_ratio <= 1.25:
        v_status, v_label = "pass", "量能健康"
        v_desc = f"量比(vs 5日均量) {vol_ratio:.2f}x，成交额 {amount_yi:.2f} 亿，换手 {turnover:.2f}%，呈良性缩量整理。"
    elif vol_ratio > 1.25 and pct_chg > 0:
        v_status, v_label = "pass", "放量反抽"
        v_desc = f"量比 {vol_ratio:.2f}x 且收涨 {pct_chg:+.2f}%，资金回流明显。"
    else:
        v_status, v_label = "warn", "量能分歧"
        v_desc = f"量比 {vol_ratio:.2f}x（成交额 {amount_yi:.2f} 亿），需警惕放量下杀或极度地量阴跌。"
    checks.append({
        "key": "volume",
        "title": "量能确认",
        "indicator": "成交量 vs 5日均量",
        "status": v_status,
        "statusLabel": v_label,
        "metric": f"量比: {vol_ratio:.2f}x / 换手: {turnover:.2f}%",
        "detail": v_desc,
    })

    # 5. 盘中择时
    if above_vwap:
        tm_status, tm_label = "pass", "站稳均价线"
        tm_desc = f"当前价({price:.2f})位于当日分时均价线({vwap:.2f})上方，日内承接占优。"
    else:
        tm_status, tm_label = "warn", "均价线下方"
        tm_desc = f"当前价({price:.2f})低于当日分时均价线({vwap:.2f})，建议等待尾盘重新站回。"
    checks.append({
        "key": "timing",
        "title": "盘中择时",
        "indicator": "分时均价线 (VWAP)",
        "status": tm_status,
        "statusLabel": tm_label,
        "metric": f"VWAP: {vwap:.2f}",
        "detail": tm_desc,
    })

    # 6. 板块共振
    if idx_pct >= 0:
        s_status, s_label = "pass", "板块共振"
        s_desc = f"{INDEX_NAME}报 {idx_close:.2f}（{idx_pct:+.2f}%），板块整体偏强形成顺风环境。"
    elif idx_pct >= -1.0:
        s_status, s_label = "warn", "震荡整理"
        s_desc = f"{INDEX_NAME}微调 {idx_pct:+.2f}%，板块无系统性风险，个股表现分化。"
    else:
        s_status, s_label = "fail", "板块拖累"
        s_desc = f"{INDEX_NAME}回调 {idx_pct:+.2f}%，板块承压，逆势抄底胜率偏低。"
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
            "stopLoss": stop_loss,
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

    # 原子写入，防止中途报错损坏文件
    tmp_path = f"{OUTPUT_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, OUTPUT_PATH)
    print(f"[完成] 已更新 {OUTPUT_PATH}，当前价: {result['stock']['price']}，结论: {result['verdict']['title']}")


if __name__ == "__main__":
    main()