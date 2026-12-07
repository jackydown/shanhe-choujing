import io
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from threading import Lock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from numpy.lib.stride_tricks import sliding_window_view as swv
from plotly.subplots import make_subplots
import streamlit as st

VERSION = 'V1.4'
CN = timezone(timedelta(hours=8))
START = '2022-01-01'          # 筹码估算仍从此时起，与 V1.0 相同
COL = ['日期', '开盘', '最高', '最低', '收盘', '换手率']
NAMES = {'000021': '深科技', '300346': '南大光电', '300655': '晶瑞电材',
         '600519': '贵州茅台', '000001': '平安银行', '300750': '宁德时代'}
CODE = re.compile(r'(?:000|001|002|003|300|301|600|601|603|605|688)\d{3}')
BS_LOCK = Lock()
GRID_LOG_STEP = np.log1p(.005)
PROVIDER_TIMEOUT = 12         # 每个数据源 12 秒，超时跳过
HTTP_TIMEOUT = (5, 12)
TENCENT_PAGE_CAP = 640
MAX_TENCENT_PAGES = 5         # 约 3200 根日线，供五档区位使用
CHIP_PROFIT_LOW = 30          # 获利盘低于此为筹码偏低
CHIP_PROFIT_HIGH = 70         # 获利盘高于此为筹码偏高
CHIP_BELOW_COST = 0.05        # 收盘比估算均成本低至少 5%，视为明显低于
ZONE_READY_BARS = 999        # MA250 的 750 日分位所需最少日线数
MIGRATION_WEEKS = 4
DAILY_LOOKBACKS = (5, 20)
DAILY_REFERENCE = '20 个交易日前'
WEEKLY_REFERENCE = '约26周前'
MEAN_MOVE_PCT = 2.0
BAND_MOVE_PCT = 10.0
ZONE_LOW = {'低位', '偏低'}
ZONE_HIGH = {'高位', '偏高'}


def latest_week(now=None):
    now = now or datetime.now(CN)
    d = now.date()
    fri = d - timedelta(days=(d.weekday() - 4) % 7)
    if d == fri and (now.hour, now.minute) < (16, 0):
        fri -= timedelta(days=7)
    return fri


def latest_daily(now=None):
    # 北京时间 16:00 后才允许当日日线；实际日期仍以行情源为准。
    now = now or datetime.now(CN)
    d = now.date()
    if (now.hour, now.minute) < (16, 0):
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def run_with_timeout(fn, timeout, label):
    """线程超时。不用 with，避免 shutdown(wait=True) 被卡死的线程拖住。"""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(fn).result(timeout=timeout)
    except FuturesTimeoutError:
        raise ValueError(f'{label} 超时（{timeout:g}秒），已跳过')
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def clean(raw, cutoff):
    if not set(COL).issubset(raw.columns):
        raise ValueError('缺少字段：' + '、'.join(c for c in COL if c not in raw.columns))
    d = raw[COL].copy()
    d['日期'] = pd.to_datetime(d['日期'], format='%Y-%m-%d', errors='raise').dt.normalize()
    if d['日期'].isna().any() or d['日期'].duplicated().any():
        raise ValueError('包含空日期或重复日线。')
    d = d.loc[d['日期'].between(pd.Timestamp(START), pd.Timestamp(cutoff))].sort_values('日期').set_index('日期')
    if len(d) < 40:
        raise ValueError('可计算的日线不足 40 根。')
    for k in COL[1:]:
        d[k] = pd.to_numeric(d[k], errors='coerce')
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError('价格或换手率有缺失；不能把缺失换手率当作 0。')
    if (d[['开盘', '最高', '最低', '收盘']] <= 0).any().any() or (d['换手率'] < 0).any() or (d['换手率'] > 1000).any():
        raise ValueError('存在非正的前复权价格或异常换手率。')
    if (d['最高'] < d[['开盘', '最低', '收盘']].max(axis=1)).any() or (d['最低'] > d[['开盘', '收盘']].min(axis=1)).any():
        raise ValueError('开高低收数据不一致。')
    return d


def from_csv(upload, code, cutoff):
    if len(upload) > 2 * 1024 * 1024:
        raise ValueError('CSV 不应超过 2 MB。')
    d = pd.read_csv(io.BytesIO(upload), dtype={'代码': str}, encoding='utf-8-sig')
    if not {'代码', '复权'}.issubset(d.columns) or not d['代码'].eq(code).all() or not d['复权'].eq('前复权').all():
        raise ValueError('CSV 必须是所选股票的前复权日线，且含「代码」「复权」两列。')
    return clean(d, cutoff)


def eastmoney(code, cutoff):
    import akshare as ak
    return ak.stock_zh_a_hist_em(symbol=code, period='daily', start_date=START.replace('-', ''),
                                 end_date=cutoff.strftime('%Y%m%d'), adjust='qfq')


def sina(code, cutoff):
    import akshare as ak
    symbol = ('sh' if code.startswith('6') else 'sz') + code
    f = ak.stock_zh_a_hist_sina(symbol=symbol, start_date=START.replace('-', ''),
                                end_date=cutoff.strftime('%Y%m%d'), adjust='qfq')
    f = f.rename(columns=dict(zip(['date', 'open', 'high', 'low', 'close', 'turnover'], COL)))
    # This endpoint reports turnover as a fraction, unlike the Eastmoney endpoint.
    f['换手率'] = pd.to_numeric(f['换手率'], errors='coerce') * 100
    return f


def baostock_data(code, cutoff):
    import baostock as bs
    symbol = ('sh.' if code.startswith('6') else 'sz.') + code
    with BS_LOCK:
        login = bs.login()
        if login.error_code != '0':
            raise ValueError('无法连接 BaoStock。')
        try:
            q = bs.query_history_k_data_plus(symbol, 'date,open,high,low,close,turn,tradestatus',
                    start_date=START, end_date=str(cutoff), frequency='d', adjustflag='2')
            if q.error_code != '0':
                raise ValueError(q.error_msg)
            out = []
            while q.next():
                row = q.get_row_data()
                if row[-1] == '1':
                    out.append(row[:-1])
            if q.error_code != '0':
                raise ValueError(q.error_msg)
        finally:
            bs.logout()
    return pd.DataFrame(out, columns=COL)


@st.cache_data(ttl=900, show_spinner=False, max_entries=64)
def online(code, cutoff):
    errors = []
    candidates = []
    for label, provider in [('新浪 / AKShare', sina), ('东方财富 / AKShare', eastmoney), ('BaoStock', baostock_data)]:
        try:
            raw = run_with_timeout(lambda p=provider: p(code, cutoff), PROVIDER_TIMEOUT, label)
            d = clean(raw, cutoff)
            if d.index[-1].date() == cutoff:
                return d, label
            candidates.append((d, label))
            errors.append(f'{label}：最新一根为 {d.index[-1].date()}')
        except Exception as e:
            errors.append(f'{label}：{str(e)[:180]}')
    if candidates:
        return max(candidates, key=lambda x: x[0].index[-1])
    raise ValueError('\n'.join(errors))


def _symbol(code):
    return ('sh' if code.startswith('6') else 'sz') + code


def tencent_closes(code, cutoff):
    """腾讯前复权收盘价：按结束日期向更早分页，供五档区位使用。"""
    symbol, end, pages, truncated = _symbol(code), cutoff, [], False
    headers = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://gu.qq.com/', 'Accept': 'application/json,*/*'}
    for i in range(MAX_TENCENT_PAGES):
        r = requests.get('https://web.ifzq.gtimg.cn/appstock/app/fqkline/get',
                         params={'param': f'{symbol},day,,{end},1000,qfq'},
                         headers=headers, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        obj = ((r.json() or {}).get('data') or {}).get(symbol)
        if not obj:
            raise ValueError('无数据')
        rows = obj.get('qfqday') or obj.get('day') or []
        if not rows:
            break
        pages.append(rows)
        if len(rows) < TENCENT_PAGE_CAP - 5:
            break
        if i == MAX_TENCENT_PAGES - 1:
            truncated = True
            break
        end = datetime.strptime(str(rows[0][0])[:10], '%Y-%m-%d').date() - timedelta(days=1)
    seen, closes = set(), []
    for rows in pages:
        for x in rows:
            day = str(x[0])[:10]
            if day not in seen:
                seen.add(day)
                closes.append((day, float(x[2])))  # 腾讯顺序：日期, 开, 收, 高, 低, 量
    if not closes:
        raise ValueError('无明确前复权日线')
    s = pd.Series({pd.Timestamp(d): c for d, c in closes}, name='收盘').sort_index()
    s = s.loc[s.index.normalize() <= pd.Timestamp(cutoff)]
    s = s[s > 0]
    if s.empty:
        raise ValueError('截到目标日后没有可用收盘价')
    return s, truncated


def sina_closes(code, cutoff):
    import akshare as ak
    symbol = _symbol(code)
    start = (pd.Timestamp(cutoff) - pd.Timedelta(days=4800)).strftime('%Y%m%d')
    f = ak.stock_zh_a_hist_sina(symbol=symbol, start_date=start,
                                end_date=cutoff.strftime('%Y%m%d'), adjust='qfq')
    f = f.rename(columns={'date': '日期', 'close': '收盘'})
    f['日期'] = pd.to_datetime(f['日期'])
    s = f.set_index('日期')['收盘'].astype(float).sort_index()
    s = s.loc[s.index.normalize() <= pd.Timestamp(cutoff)]
    s = s[s > 0]
    if s.empty:
        raise ValueError('截到目标日后没有可用收盘价')
    return s, False


@st.cache_data(ttl=900, show_spinner=False, max_entries=64)
def online_zone(code, cutoff):
    # 先找筹码同日的区位，否则分开显示。
    errors, candidates = [], []
    for label, fn in [('腾讯 / web.ifzq.gtimg.cn', tencent_closes), ('新浪 / AKShare（区位长序列）', sina_closes)]:
        try:
            s, truncated = run_with_timeout(lambda f=fn: f(code, cutoff), PROVIDER_TIMEOUT, label)
            s = s.loc[s.index.normalize() <= pd.Timestamp(cutoff)].sort_index()
            if s.empty or (cutoff - s.index[-1].date()).days > 12:
                raise ValueError('没有距筹码日 12 天内的有效日线')
            if s.index[-1].date() == cutoff and len(s) >= ZONE_READY_BARS:
                return s, label, truncated, errors
            candidates.append((s, label, truncated))
            errors.append(f'{label}：截至 {s.index[-1].date()}，{len(s)} 根日线')
        except Exception as e:
            errors.append(f'{label}：{str(e)[:180]}')
    if candidates:
        s, label, truncated = max(candidates, key=lambda x: (x[0].index[-1].date(), len(x[0]) >= ZONE_READY_BARS, len(x[0])))
        return s, label, truncated, errors
    raise ValueError('\n'.join(errors))


def deposit(grid, low, high, middle):
    w = np.zeros(len(grid))
    ix = np.flatnonzero((grid > low) & (grid < high))
    if len(ix):
        x = grid[ix]
        w[ix] = np.minimum((x - low) / max(middle - low, 1e-12), (high - x) / max(high - middle, 1e-12))
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        w[:] = 0
        w[int(np.argmin(abs(grid - middle)))] = 1
    return w / w.sum()


def simulate(d, decay=.85, daily=False):
    lk = np.floor(np.log(d['最低'].min()) / GRID_LOG_STEP)
    hk = np.ceil(np.log(d['最高'].max()) / GRID_LOG_STEP)
    if hk - lk > 4500:
        raise ValueError('历史价格跨度异常大，请检查复权、单位或错误报价。')
    grid = np.exp(np.arange(lk, hk + 1) * GRID_LOG_STEP)
    chips = None
    marks = []
    weeks = []
    period = 'D' if daily else 'W-FRI'
    for sample, g in d.groupby(d.index.to_period(period)):
        for row in g.itertuples(index=False, name=None):
            o, h, l, c, t = row
            w = float(np.clip(t / 100, 0, 1)) * decay
            if w == 0:
                continue
            dist = deposit(grid, l, h, (o + h + l + c) / 4)
            chips = dist if chips is None else (1 - w) * chips + w * dist
        if chips is None:
            continue
        c = float(g['收盘'].iloc[-1])
        cum = np.cumsum(chips)
        lo, hi = grid[np.minimum(np.searchsorted(cum, [.05, .95]), len(grid) - 1)]
        weeks.append(dict(date=g.index[-1], week=sample.end_time.normalize(), open=g['开盘'].iloc[0],
             high=g['最高'].max(), low=g['最低'].min(), close=c, mean=float(grid @ chips),
             profit=float(chips[grid <= c].sum() * 100), p05=lo, p95=hi,
             width90=(hi - lo) / (hi + lo) * 100))
        marks.append(chips.copy())
    if not marks:
        raise ValueError('本段换手率一直为 0，无法估算成本分布。')
    return grid, pd.DataFrame(weeks), marks


def old_peak_band(grid, reference, current):
    peak = float(grid[np.argmax(reference)])
    lo, hi = peak * .95, peak * 1.05
    mask = (grid >= lo) & (grid <= hi)
    return {'peak': peak, 'lo': lo, 'hi': hi, 'mask': mask,
            'previous': float(reference[mask].sum() * 100),
            'current': float(current[mask].sum() * 100)}


def comparisons(grid, weeks, marks, daily=False):
    now = weeks.iloc[-1]
    old = {}
    if daily:
        for n in DAILY_LOOKBACKS:
            if len(weeks) > n:
                old[f'{n} 个交易日前'] = (weeks.iloc[-1 - n], marks[-1 - n])
    else:
        for label, n in [('约13周前', 13), (WEEKLY_REFERENCE, 26)]:
            dates = np.flatnonzero(weeks['week'].le(now['week'] - pd.Timedelta(weeks=n)).to_numpy())
            if dates.size:
                i = int(dates[-1])
                old[label] = (weeks.iloc[i], marks[i])
    ref = DAILY_REFERENCE if daily else WEEKLY_REFERENCE
    change = old_peak_band(grid, old[ref][1], marks[-1]) if ref in old else None
    return now, old, change


def migration_snapshot(weeks, marks, change, daily=False):
    cur = weeks.iloc[-1]
    if daily:
        i = len(weeks) - 1 - DAILY_LOOKBACKS[0]
        if i < 0:
            return None
    else:
        # 按四个自然周找对照，不拿更早一周替代。
        target = cur['week'] - pd.Timedelta(weeks=MIGRATION_WEEKS)
        ix = np.flatnonzero(weeks['week'].eq(target).to_numpy())
        if not ix.size:
            return None
        i = int(ix[-1])
    prev = weeks.iloc[i]
    mean_pct = float((cur['mean'] / prev['mean'] - 1) * 100)
    w0, w1 = (float(row['p95'] - row['p05']) for row in (prev, cur))
    mean_label = '均成本上移' if mean_pct >= MEAN_MOVE_PCT else '均成本下移' if mean_pct <= -MEAN_MOVE_PCT else '均成本变化不大'
    if w0 == 0:
        width_label = '成本带变宽' if w1 > 0 else '成本带宽度变化不大'
    elif w1 <= w0 * (1 - BAND_MOVE_PCT / 100):
        width_label = '成本带收窄'
    elif w1 >= w0 * (1 + BAND_MOVE_PCT / 100):
        width_label = '成本带变宽'
    else:
        width_label = '成本带宽度变化不大'
    band_before = float(marks[i][change['mask']].sum() * 100) if change is not None else None
    return prev, cur, mean_pct, w0, w1, mean_label, width_label, band_before


def price_band_text(change):
    return f"{change['lo']:.2f}–{change['hi']:.2f} 元"


def render_migration(weeks, marks, change, daily=False):
    st.subheader('近 5 个交易日成本迁移' if daily else '近 4 周成本迁移')
    snapshot = migration_snapshot(weeks, marks, change, daily)
    if snapshot is None:
        st.caption('没有足够的历史读数，暂不判断。' if daily else '四周前没有可比的周线读数，暂不判断。')
        return
    prev, cur, pct, w0, w1, mean_label, width_label, band_before = snapshot
    st.markdown(f'**{mean_label}，{width_label}**')
    st.caption(f"对比实际行情日：{prev['date']:%Y-%m-%d} → {cur['date']:%Y-%m-%d}")
    st.markdown(f"- 估算均成本：{prev['mean']:.2f} → {cur['mean']:.2f} 元（{pct:+.1f}%）\n"
                f"- 90% 成本带宽：{w0:.2f} → {w1:.2f} 元")
    if change is not None:
        st.markdown(f"- 同一旧峰带（{price_band_text(change)}）："
                    f"{band_before:.1f}% → {change['current']:.1f}%")
    else:
        st.caption('20 个交易日前的参考历史不足，暂无旧峰带。' if daily else '约 26 周前的参考历史不足，暂无旧峰带。')


def rsi(s, n):
    delta = s.diff()
    a = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    b = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + a / b)).mask((a == 0) & (b == 0), 50)


def rpct(x, W):
    """滚动分位（0-100）：当天值在“含当天的最近 W 个值”里的位置；窗口不全或含 NaN 则为 NaN。只用过去数据。"""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) < W:
        return out
    w = swv(x, W)
    ok = np.isfinite(w).all(axis=1)
    out[W - 1:] = np.where(ok, (w <= x[W - 1:, None]).mean(1) * 100, np.nan)
    return out


def tier5_vec(M):
    """综合分=各项分位均值。低位：<20 且至少 75% 的项 ≤35；偏低：<40 且至少 50% ≤35；
    高位：≥80 且至少 75% ≥65；偏高：≥60 且至少 50% ≥65；否则中性。任一项缺失则为“预热”。"""
    v = np.asarray(M, float)
    ok = np.isfinite(v)
    n = ok.sum(1)
    full = n == v.shape[1]
    s = np.where(full, np.nansum(v, 1) / np.maximum(n, 1), np.nan)
    lo = ((v <= 35) & ok).sum(1)
    hi = ((v >= 65) & ok).sum(1)
    k = v.shape[1]
    tier = np.select(
        [~full, (s < 20) & (lo >= np.ceil(.75 * k)), (s < 40) & (lo * 2 >= k),
         (s >= 80) & (hi >= np.ceil(.75 * k)), (s >= 60) & (hi * 2 >= k)],
        ['预热', '低位', '偏低', '高位', '偏高'], default='中性')
    return s, tier


def zone_frame(p):
    """逐日区位。三项价格类指标与猎手 V4.2 相同：
    价格分位（500/750 日均值）、RSI135 分位（750 日）、MA250 偏离分位（750 日）。"""
    p = p.astype(float)
    r135 = rsi(p, 135)
    ma250 = p.rolling(250).mean()
    dev = p / ma250 - 1
    p500, p750 = rpct(p.values, 500), rpct(p.values, 750)
    price = np.where(np.isnan(p500), p750, np.where(np.isnan(p750), p500, (p500 + p750) / 2))
    Z = pd.DataFrame({'价格分位': price, 'RSI135分位': rpct(r135.values, 750), 'MA250偏离分位': rpct(dev.values, 750)}, index=p.index)
    score, tier = tier5_vec(Z.to_numpy())
    Z['综合分'], Z['区位'] = score, tier
    Z['RSI135'] = r135
    Z['MA250'], Z['偏离MA250%'] = ma250, dev * 100
    return Z


def zone_run(Z):
    """当前区位已持续多少个交易日，以及起始日。"""
    z = Z['区位']
    changed = z.ne(z.shift())
    start = changed[changed].index[-1]
    return int((z.index >= start).sum()), start


def chip_position(cur):
    """筹码位置。偏低：获利盘 <30%，或收盘比估算均成本低至少 5%；
    偏高：获利盘 >70%；否则中性。"""
    close, mean, profit = float(cur['close']), float(cur['mean']), float(cur['profit'])
    below = close < mean * (1 - CHIP_BELOW_COST)
    if profit > CHIP_PROFIT_HIGH:
        why = f'获利盘 {profit:.1f}% 高于 {CHIP_PROFIT_HIGH:.0f}%'
        return '筹码偏高', why
    if profit < CHIP_PROFIT_LOW or below:
        parts = []
        if profit < CHIP_PROFIT_LOW:
            parts.append(f'获利盘 {profit:.1f}% 低于 {CHIP_PROFIT_LOW:.0f}%')
        if below:
            parts.append(f'收盘比估算均成本低 {(1 - close / mean) * 100:.1f}%（至少 {CHIP_BELOW_COST * 100:.0f}% 视为明显偏低）')
        return '筹码偏低', '；'.join(parts)
    return '筹码中性', f'获利盘 {profit:.1f}%，收盘相对估算均成本 {(close / mean - 1) * 100:+.1f}%'


def combined_sentence(tier, chip, asof_zone, asof_chip):
    if asof_zone is None:
        return '五档区位没有可用读数，暂只展示筹码位置。'
    if asof_zone != asof_chip:
        return '两项行情日期不同，仅分开观察，暂不合读。'
    if tier == '预热':
        core = f'区位历史还不够，暂只展示{chip}。'
    elif tier in ZONE_LOW and chip == '筹码偏低':
        core = '两边都偏低。'
    elif tier in ZONE_HIGH and chip == '筹码偏高':
        core = '两边都偏高。'
    elif tier == '中性' and chip == '筹码中性':
        core = '两边都是中性。'
    else:
        core = f'区位是{tier}，{chip}，两项位置读数不一致。'
    return core + '仅作位置参考，不是买卖信号。'


def loss_side(grid, close):
    # 成本等于收盘时不计入套牢盘，与现有获利盘的 <= 口径互补。
    return grid > close


def chip_plot(grid, weeks, marks, daily=False):
    cur, old, _ = comparisons(grid, weeks, marks, daily)
    latest = marks[-1] * 100
    fig = go.Figure()
    loss = loss_side(grid, cur['close'])
    for name, color, mask in (
        ('当前未套牢盘', '#38bda9', ~loss),
        ('当前估算套牢盘', '#6b86b5', loss),
    ):
        fig.add_bar(x=grid[mask], y=latest[mask], width=grid[mask] * .0048,
                    name=name, marker_color=color,
                    hovertemplate=name + '<br>成本价 %{x:.2f} 元<br>估算占比 %{y:.2f}%<extra></extra>')
    older = DAILY_REFERENCE if daily else WEEKLY_REFERENCE
    for label, (r, h) in old.items():
        color, dash = ('#ae91fa', 'dot') if label == older else ('#edaa35', 'dash')
        fig.add_scatter(x=grid, y=h * 100, name=f"{label} · {r['date']:%Y-%m-%d}",
                        line=dict(color=color, dash=dash, width=2),
                        hovertemplate='价格 %{x:.2f}<br>估算占比 %{y:.2f}%')
    active = np.flatnonzero(np.max(np.vstack([latest] + [m * 100 for _, m in old.values()]), axis=0) > .005)
    if active.size:
        fig.update_xaxes(range=[grid[active[0]] * .96, grid[active[-1]] * 1.04])
    fig.add_vline(x=cur['close'], line_color='#c7d2de', line_dash='dash')
    fig.update_layout(height=380, barmode='overlay', dragmode=False, margin=dict(l=8, r=8, t=10, b=8),
                      legend=dict(orientation='h', y=-.25), xaxis_title='前复权价格（元）', yaxis_title='估算占比 %')
    return fig


def trend_plot(weeks, daily=False):
    w = weeks.tail(120 if daily else 104)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=(.68, .32), vertical_spacing=.08)
    fig.add_trace(go.Candlestick(x=w.date, open=w.open, high=w.high, low=w.low, close=w.close,
             increasing_line_color='#e66b72', decreasing_line_color='#39b6a1', name='日线' if daily else '周线'), row=1, col=1)
    fig.add_scatter(x=w.date, y=w['mean'], name='估算平均成本', line_color='#edaa35', row=1, col=1)
    fig.add_scatter(x=w.date, y=w.profit, name='估算获利盘占比', line_color='#55c3b4', row=2, col=1)
    fig.update_layout(height=460, dragmode=False, margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation='h', y=-.17))
    fig.update_xaxes(rangeslider_visible=False)
    if daily:
        fig.update_xaxes(rangebreaks=[dict(bounds=['sat', 'mon'])])
    fig.update_yaxes(range=[0, 100], ticksuffix='%', row=2, col=1)
    return fig


def demo_prices(cutoff):
    # 约 1200 个工作日，演示里五档区位也能算出（非真实行情）。
    dates = pd.bdate_range(end=pd.Timestamp(cutoff), periods=1200)
    t = np.arange(len(dates))
    c = 20 + .023 * t + np.sin(t / 13.0) * 2 + .4 * np.cos(t * .53)
    return pd.DataFrame({'开盘': c - .07, '最高': c + .32, '最低': c - .33,
                         '收盘': c, '换手率': 2.0 + 1.5 * np.cos(t * .18)}, index=dates)


def _zone_state(prices, asof):
    """截止 asof 的区位读数；历史不足则为预热。"""
    Z = zone_frame(prices)
    Z = Z.loc[Z.index <= pd.Timestamp(asof)]
    if Z.empty:
        return dict(Z=Z, last=None, tier='预热', score=np.nan, days=0, start=None)
    last = Z.iloc[-1]
    tier = str(last['区位'])
    days, start = zone_run(Z)
    return dict(Z=Z, last=last, tier=tier, score=last['综合分'], days=days, start=start)


def render_reading(zs, chip, why, cur, zone_note):
    tier, score, days, start, last = (zs[k] for k in ('tier', 'score', 'days', 'start', 'last'))
    asof_zone = pd.Timestamp(last.name).date() if last is not None else None
    asof_chip = cur['date'].date()
    st.subheader('综合读数')
    a, b = st.columns(2)
    if asof_zone is None:
        a.metric('五档区位', '暂无数据')
    elif tier == '预热':
        a.metric('五档区位', '预热')
        a.caption(f'历史不足，约需 {ZONE_READY_BARS} 个交易日才能判断区位。')
    else:
        a.metric('五档区位', tier, delta=None)
        stay = f'已持续 {days} 个交易日'
        if start is not None:
            stay += f'（自 {pd.Timestamp(start):%Y-%m-%d}）'
        if pd.notna(score):
            stay += f' ｜ 综合分 {score:.0f}'
        a.caption(stay)
        if last is not None:
            a.caption(f"价格分位 {last['价格分位']:.0f} · RSI135 分位 {last['RSI135分位']:.0f} · "
                      f"MA250 偏离分位 {last['MA250偏离分位']:.0f}"
                      f"（RSI135={last['RSI135']:.1f}，偏离 MA250 {last['偏离MA250%']:.1f}%）")
    if asof_zone is not None:
        a.caption(f'区位截至 {asof_zone}')
    b.metric('筹码位置', chip)
    b.caption(why)
    b.caption(f'筹码截至 {asof_chip}')
    sentence = combined_sentence(tier, chip, asof_zone, asof_chip)
    if asof_zone is not None and asof_zone != asof_chip:
        st.warning(sentence)
    else:
        st.info(sentence)
    if zone_note:
        st.caption(zone_note)
    st.caption('五档区位沿用猎手 V4.2 的价格类规则；筹码位置由本页的获利盘和均成本得出。都只是位置参考，不是买卖信号。')


def main():
    st.set_page_config(page_title=f'山河筹镜 {VERSION}', layout='centered')
    st.title('山河筹镜')
    st.caption(f'{VERSION} ｜ 日线／周线筹码观察 + 五档区位 · 模型估算，不是持仓实录，不是买卖信号')
    st.write('比较同一只股票的成本分布有没有上移、下移或收窄，并对照猎手的五档区位。')
    mode = st.radio('观察周期', ('周线', '日线'), horizontal=True)
    daily = mode == '日线'
    result_key = 'chips_' + mode
    picks = {'深科技 000021': '000021', '南大光电 300346': '300346', '晶瑞电材 300655': '300655', '输入其他代码': ''}
    limit = latest_daily() if daily else latest_week()
    st.caption('日线：只看收盘，比较 5、20 个交易日前。' if daily else '周线：只看已结束的周，比较约 13、26 周前。')
    with st.form('load'):
        selected = st.selectbox('常用股票', list(picks))
        custom = st.text_input('其他沪深代码（填了优先用）', placeholder='例如 600519', max_chars=6)
        with st.expander('行情日期与备用 CSV'):
            end = st.date_input('截至哪一天' if daily else '截至哪一周（选该周周五）', limit,
                                min_value=pd.Timestamp('2022-07-01').date(), max_value=limit,
                                key='end_' + mode)
            uploaded = st.file_uploader('前复权日线 CSV（可选）')
            st.caption('字段：日期、开盘、最高、最低、收盘、换手率、代码、复权。换手率填百分数：3.2 表示 3.2%。筹码仍从 2022 年起算；五档区位另取更长日线。')
        run = st.form_submit_button('生成筹码对比', type='primary')
    demo = st.button('先看演示（模拟数据）')
    if demo:
        cutoff = limit
        d = demo_prices(cutoff)
        grid, weeks, marks = simulate(d, daily=daily)
        zs = _zone_state(d['收盘'], weeks.iloc[-1]['date'])
        st.session_state[result_key] = ('DEMO', cutoff, '模拟数据 · 非真实行情', d.index[0].date(),
                                     grid, weeks, marks, zs, '演示序列约 1200 个工作日，非真实行情。', [])
    if run:
        st.session_state.pop(result_key, None)
        code = custom.strip() or picks[selected]
        if not CODE.fullmatch(code):
            st.error('请输入一只有效的沪深 A 股六位代码。')
            return
        cutoff = min(end, limit) if daily else end - timedelta(days=(end.weekday() - 4) % 7)
        try:
            with st.spinner(f'读取日线并计算{mode}成本分布与五档区位…'):
                if uploaded is not None:
                    d, source = from_csv(uploaded.getvalue(), code, cutoff), '手动 CSV'
                else:
                    d, source = online(code, cutoff)
                grid, weeks, marks = simulate(d, daily=daily)
                zone_note, zone_errors = '', []
                try:
                    asof_chip = weeks.iloc[-1]['date']
                    prices, zsrc, truncated, zone_errors = online_zone(code, asof_chip.date())
                    zs = _zone_state(prices, asof_chip)
                    zone_note = f'区位行情：{zsrc} ｜ {prices.index[0].date()} 至 {prices.index[-1].date()} ｜ {len(prices)} 根日线'
                    if truncated:
                        zone_note += '。更早的日线未取全（约 3000 根上限），一般仍够判断区位。'
                except (ValueError, KeyError, OSError) as zexc:
                    zs = _zone_state(pd.Series(dtype=float, name='收盘'), weeks.iloc[-1]['date'])
                    zone_note = '未取得可用的区位长序列。'
                    zone_errors = [str(zexc)]
            st.session_state[result_key] = (code, cutoff, source, d.index[0].date(),
                                         grid, weeks, marks, zs, zone_note, zone_errors)
        except (ValueError, KeyError, OSError) as exc:
            st.error('未能生成筹码对比。可稍后重试，或用带换手率的前复权日线 CSV。')
            with st.expander('查看原因'):
                st.text(str(exc))
            return
    if result_key not in st.session_state:
        st.info(f'选一只股票，点「生成筹码对比」查看{mode}结果。')
        return
    code, cutoff, source, start, grid, weeks, marks, zs, zone_note, zone_errors = st.session_state[result_key]
    cur, old, change = comparisons(grid, weeks, marks, daily)
    chip, why = chip_position(cur)
    st.subheader(f"{NAMES.get(code, '演示' if code == 'DEMO' else code)} · {mode}成本分布")
    target_label = '目标日期' if daily else '目标周五'
    st.caption(f"{code} ｜ {source} ｜ 日线 {start} 至 {cur['date']:%Y-%m-%d} ｜ {target_label} {cutoff}")
    if daily and cur['date'].date() != cutoff:
        st.warning('没有目标日的行情，可能是休市、停牌或数据延迟。以下仅为所示日期的读数。')
    elif not daily and cur['date'].date() < cutoff - timedelta(days=4):
        st.warning('最新行情早于目标周。可能是节假日、停牌或数据延迟，不当作目标周的读数。')
    elif not daily and cur['date'].date() != cutoff:
        st.caption('目标周五没有读到该股日线，可能是休市、停牌或数据延迟；估算仅截至上方显示的最后一根日线。')
    if len(old) < 2:
        st.info('历史不足时，只画已有的时点，不用更早或更近的数据代替。')
    render_reading(zs, chip, why, cur, zone_note)
    if zone_errors:
        with st.expander('查看区位取数原因'):
            st.text('\n'.join(zone_errors))
    a, b = st.columns(2)
    a.metric('最后交易日收盘', f"{cur['close']:.2f} 元")
    b.metric('估算平均成本', f"{cur['mean']:.2f} 元")
    a.metric('估算获利盘占比', f"{cur['profit']:.1f}%")
    b.metric('90% 估算成本区间', f"{cur['p05']:.2f}–{cur['p95']:.2f}")
    render_migration(weeks, marks, change, daily)
    loss_pct = float(marks[-1][loss_side(grid, cur['close'])].sum() * 100)
    st.markdown(f"**估算套牢盘：{loss_pct:.1f}%**")
    st.caption(f"{cur['date']:%Y-%m-%d} 收盘 {cur['close']:.2f} 元（白色竖虚线）。蓝灰柱合计为套牢盘，只计成本高于收盘价的部分。")
    st.plotly_chart(chip_plot(grid, weeks, marks, daily), config={'displayModeBar': False, 'scrollZoom': False})
    if change is not None:
        position = '上方' if change['lo'] > cur['close'] else '下方' if change['hi'] < cur['close'] else '现价所在的'
        st.markdown(f"**{position}旧成本带 {price_band_text(change)}："
                    f"估算占比 {change['previous']:.1f}% → {change['current']:.1f}%**")
        ref_day = old[DAILY_REFERENCE if daily else WEEKLY_REFERENCE][0]['date']
        st.caption(f"对比 {ref_day:%Y-%m-%d} 与当前。以当时的主峰 {change['peak']:.2f} 元为中心，"
                   "上下各 5%。不代表原持有人留仓，也不是买卖价位。")
    with st.expander(f'看{mode}与成本变化', expanded=False):
        st.plotly_chart(trend_plot(weeks, daily), config={'displayModeBar': False, 'scrollZoom': False})
    view = weeks[['date', 'close', 'mean', 'profit', 'p05', 'p95', 'width90']].copy()
    view['date'] = view['date'].dt.strftime('%Y-%m-%d')
    view.columns = ['行情日期', '收盘', '估算平均成本', '估算获利盘%', '成本P05', '成本P95', '相对带宽%']
    view.insert(0, '行情来源', source)
    fname = f'筹镜_{code}_日线_{cutoff}.csv' if daily else f'筹镜_{code}_{cutoff}.csv'
    st.download_button(f'下载{mode}估算 CSV', view.round(3).to_csv(index=False).encode('utf-8-sig'),
                       fname, mime='text/csv')
    with st.expander('计算方法与局限'):
        st.write('筹码：使用前复权日线和当日换手率，起始于 2022-01-01（与 V1.0 相同）。按日以同一比例减少旧分布并加入新分布：比例为当日换手率（最多 100%）× 0.85。新分布在当日高低价之间做三角近似，日线视图取每个交易日收盘，周线取每周最后一根日线。默认北京时间 16:00 后才纳入当日日线；休市和停牌以实际取数日期为准。')
        st.write('筹码位置：获利盘低于 30%，或收盘比估算均成本低至少 5%，记为筹码偏低；获利盘高于 70%，记为筹码偏高；其余为筹码中性。')
        st.write('五档区位：与猎手 V4.2 相同，用更长的前复权收盘价（优先腾讯分页，约 3000 根）。三项为价格分位（500/750 日均值）、RSI135 分位（750 日）、MA250 偏离分位（750 日）。综合分是三项分位的均值。低位：综合分 <20 且至少 75% 的项 ≤35；偏低：<40 且至少 50% ≤35；高位：≥80 且至少 75% ≥65；偏高：≥60 且至少 50% ≥65；否则中性。任一项算不出则为预热。')
        st.write(f'成本迁移：日线比较相隔 5 根有效日线，周线比较相隔 4 个自然周的读数。均成本变化达到 ±{MEAN_MOVE_PCT:g}% 才标上移或下移；'
                 f'90% 成本带宽用上下界之差（元），相对变化达到 ±{BAND_MOVE_PCT:g}% 才标变宽或收窄。'
                 '这些是读图阈值，不是经过回测的交易规则。旧峰带始终用同一组价格上下界。')
        st.write('0.85 是模型假设，不是测得的持仓比例。前复权历史可能被事后调整；筹码还受历史起点和分箱影响。区位用的长序列与筹码用的短序列可能来自不同行情源，收盘价会有很小差别。不能识别持有人、真实成交成本或主力行为，不作买卖信号。')


if __name__ == '__main__':
    main()
