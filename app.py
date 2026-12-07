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

VERSION = 'V1.1'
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
OVERHEAD_MIN = 5              # 旧峰价格带当前占比达到 5% 才作为减仓参考价位
ZONE_LOW = {'低位', '偏低'}
ZONE_HIGH = {'高位', '偏高'}


def latest_week(now=None):
    now = now or datetime.now(CN)
    d = now.date()
    fri = d - timedelta(days=(d.weekday() - 4) % 7)
    if d == fri and (now.hour, now.minute) < (16, 0):
        fri -= timedelta(days=7)
    return fri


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
            if d.index[-1].date() >= cutoff - timedelta(days=4):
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
    """更长的前复权收盘价，只用于五档区位；不改变筹码估算用的短序列。"""
    errors = []
    for label, fn in [('腾讯 / web.ifzq.gtimg.cn', tencent_closes), ('新浪 / AKShare（区位长序列）', sina_closes)]:
        try:
            s, truncated = run_with_timeout(lambda f=fn: f(code, cutoff), PROVIDER_TIMEOUT, label)
            if (cutoff - s.index[-1].date()).days > 12:
                raise ValueError(f'最新一根为 {s.index[-1].date()}，比目标日早超过 12 天')
            if len(s) < 200:
                raise ValueError(f'日线不足 200 根（仅 {len(s)} 根）')
            return s, label, truncated, errors
        except Exception as e:
            errors.append(f'{label}：{str(e)[:180]}')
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


def simulate(d, decay=.85):
    lk = np.floor(np.log(d['最低'].min()) / GRID_LOG_STEP)
    hk = np.ceil(np.log(d['最高'].max()) / GRID_LOG_STEP)
    if hk - lk > 4500:
        raise ValueError('历史价格跨度异常大，请检查复权、单位或错误报价。')
    grid = np.exp(np.arange(lk, hk + 1) * GRID_LOG_STEP)
    chips = None
    marks = []
    weeks = []
    for week, g in d.groupby(d.index.to_period('W-FRI')):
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
        weeks.append(dict(date=g.index[-1], week=week.end_time.normalize(), open=g['开盘'].iloc[0],
             high=g['最高'].max(), low=g['最低'].min(), close=c, mean=float(grid @ chips),
             profit=float(chips[grid <= c].sum() * 100), p05=lo, p95=hi,
             width90=(hi - lo) / (hi + lo) * 100))
        marks.append(chips.copy())
    if not marks:
        raise ValueError('本段换手率一直为 0，无法估算成本分布。')
    return grid, pd.DataFrame(weeks), marks


def comparisons(grid, weeks, marks):
    now = weeks.iloc[-1]
    old = {}
    for label, n in [('约13周前', 13), ('约26周前', 26)]:
        dates = np.flatnonzero(weeks['week'].le(now['week'] - pd.Timedelta(weeks=n)).to_numpy())
        if dates.size:
            i = int(dates[-1])
            old[label] = (weeks.iloc[i], marks[i])
    change = None
    if '约26周前' in old:
        r, m = old['约26周前']
        peak = grid[np.argmax(m)]
        mask = (grid >= peak * .95) & (grid <= peak * 1.05)
        change = (peak, float(m[mask].sum() * 100), float(marks[-1][mask].sum() * 100))
    return now, old, change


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


def _price_band(a, b):
    if min(a, b) >= 10:
        return f'{a:.0f}–{b:.0f}'
    return f'{a:.1f}–{b:.1f}'


def overhead_text(cur, change):
    """旧峰仍在现价上方、且该 ±5% 价格带当前占比 ≥5% 时，作为减仓参考价位。"""
    if not change:
        return ''
    peak, _prev, now = change
    close, mean = float(cur['close']), float(cur['mean'])
    if peak <= close or now < OVERHEAD_MIN:
        return ''
    if close < mean < peak:
        band = _price_band(mean, peak)
    else:
        band = _price_band(peak * .95, peak * 1.05)
    return f'上方约 {band} 元仍有估算筹码（约 26 周前主峰附近，当前占比 {now:.1f}%），可作减仓参考价位，不是卖点。'


def combined_sentence(tier, chip, cur, change):
    band = overhead_text(cur, change)
    if tier == '预热':
        core = f'区位历史还不够，暂不能判断五档区间；目前是{chip}。'
    elif tier in ZONE_LOW and chip == '筹码偏低':
        core = '两边都偏低，位置参考更一致。'
    elif tier in ZONE_HIGH and chip == '筹码偏高':
        core = '两边都偏高，位置参考更一致。'
    elif (tier in ZONE_LOW and chip == '筹码偏高') or (tier in ZONE_HIGH and chip == '筹码偏低'):
        core = f'两边不一致，谨慎参考：区位是{tier}，{chip}。'
    elif tier == '中性' and chip == '筹码中性':
        core = '两边都是中性，位置参考一般。'
    else:
        core = f'一边是{tier}，一边是{chip}，没有形成同向参考，宜谨慎看待。'
    disc = '区位和筹码都只是位置参考，不是买卖信号。'
    return ''.join(x for x in (core, band, disc) if x)


def chip_plot(grid, weeks, marks):
    cur, old, _ = comparisons(grid, weeks, marks)
    latest = marks[-1] * 100
    fig = go.Figure()
    fig.add_bar(x=grid, y=latest, width=grid * .0048, name=f"当前 · {cur['date']:%m-%d}",
                marker_color=np.where(grid <= cur['close'], '#38bda9', '#6b86b5'),
                hovertemplate='价格 %{x:.2f}<br>估算占比 %{y:.2f}%<extra></extra>')
    for (label, (r, h)), color, dash in zip(old.items(), ['#edaa35', '#ae91fa'], ['dash', 'dot']):
        fig.add_scatter(x=grid, y=h * 100, name=f"{label} · {r['date']:%Y-%m-%d}",
                        line=dict(color=color, dash=dash, width=2),
                        hovertemplate='价格 %{x:.2f}<br>估算占比 %{y:.2f}%')
    active = np.flatnonzero(np.max(np.vstack([latest] + [m * 100 for _, m in old.values()]), axis=0) > .005)
    if active.size:
        fig.update_xaxes(range=[grid[active[0]] * .96, grid[active[-1]] * 1.04])
    fig.add_vline(x=cur['close'], line_color='#c7d2de', line_dash='dash')
    fig.update_layout(height=355, dragmode=False, margin=dict(l=8, r=8, t=10, b=8),
                      legend=dict(orientation='h', y=-.25), xaxis_title='前复权价格（元）', yaxis_title='估算占比 %')
    return fig


def trend_plot(weeks):
    w = weeks.tail(104)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=(.68, .32), vertical_spacing=.08)
    fig.add_trace(go.Candlestick(x=w.date, open=w.open, high=w.high, low=w.low, close=w.close,
             increasing_line_color='#e66b72', decreasing_line_color='#39b6a1', name='周线'), row=1, col=1)
    fig.add_scatter(x=w.date, y=w['mean'], name='估算平均成本', line_color='#edaa35', row=1, col=1)
    fig.add_scatter(x=w.date, y=w.profit, name='估算获利盘占比', line_color='#55c3b4', row=2, col=1)
    fig.update_layout(height=460, dragmode=False, margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation='h', y=-.17))
    fig.update_xaxes(rangeslider_visible=False)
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


def render_reading(tier, score, days, start, last, chip, why, cur, change, zone_note):
    st.subheader('综合读数')
    a, b = st.columns(2)
    if tier == '预热':
        a.metric('五档区位', '预热')
        a.caption('历史不足（约需 890 个交易日）才能判断区位。')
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
    b.metric('筹码位置', chip)
    b.caption(why)
    st.info(combined_sentence(tier, chip, cur, change))
    if zone_note:
        st.caption(zone_note)
    st.caption('五档区位沿用猎手 V4.2 的价格类规则；筹码位置由本页的获利盘和均成本得出。都只是位置参考，不是买卖信号。')


def main():
    st.set_page_config(page_title=f'山河筹镜 {VERSION}', layout='centered')
    st.title('山河筹镜')
    st.caption(f'{VERSION} ｜ 周线筹码观察 + 五档区位 · 模型估算，不是持仓实录，不是买卖信号')
    st.write('比较同一只股票的成本分布有没有上移、下移或收窄，并对照猎手的五档区位。')
    picks = {'深科技 000021': '000021', '南大光电 300346': '300346', '晶瑞电材 300655': '300655', '输入其他代码': ''}
    with st.form('load'):
        selected = st.selectbox('常用股票', list(picks))
        custom = st.text_input('其他沪深代码（填了优先用）', placeholder='例如 600519', max_chars=6)
        with st.expander('行情日期与备用 CSV'):
            end = st.date_input('截至哪一周（选该周周五）', latest_week(), min_value=pd.Timestamp('2022-07-01').date(), max_value=latest_week())
            uploaded = st.file_uploader('前复权日线 CSV（可选）')
            st.caption('字段：日期、开盘、最高、最低、收盘、换手率、代码、复权。换手率填百分数：3.2 表示 3.2%。筹码仍从 2022 年起算；五档区位另取更长日线。')
        run = st.form_submit_button('生成筹码对比', type='primary')
    demo = st.button('先看演示（模拟数据）')
    if demo:
        cutoff = latest_week()
        d = demo_prices(cutoff)
        grid, weeks, marks = simulate(d)
        zs = _zone_state(d['收盘'], weeks.iloc[-1]['date'])
        st.session_state['chips'] = ('DEMO', cutoff, '模拟数据 · 非真实行情', d.index[0].date(),
                                     grid, weeks, marks, zs, '演示序列约 1200 个工作日，非真实行情。', [])
    if run:
        st.session_state.pop('chips', None)
        code = custom.strip() or picks[selected]
        if not CODE.fullmatch(code):
            st.error('请输入一只有效的沪深 A 股六位代码。')
            return
        cutoff = end - timedelta(days=(end.weekday() - 4) % 7)
        try:
            with st.spinner('读取日线并计算周末成本分布与五档区位…'):
                if uploaded is not None:
                    d, source = from_csv(uploaded.getvalue(), code, cutoff), '手动 CSV'
                else:
                    d, source = online(code, cutoff)
                grid, weeks, marks = simulate(d)
                zone_note, zone_errors = '', []
                try:
                    prices, zsrc, truncated, zone_errors = online_zone(code, cutoff)
                    zs = _zone_state(prices, weeks.iloc[-1]['date'])
                    zone_note = f'区位行情：{zsrc} ｜ {prices.index[0].date()} 至 {prices.index[-1].date()} ｜ {len(prices)} 根日线'
                    if truncated:
                        zone_note += '。更早的日线未取全（约 3000 根上限），一般仍够判断区位。'
                except (ValueError, KeyError, OSError) as zexc:
                    zs = _zone_state(pd.Series(dtype=float, name='收盘'), weeks.iloc[-1]['date'])
                    zone_note = '区位长序列未能取得，五档区位暂记为预热。'
                    zone_errors = [str(zexc)]
            st.session_state['chips'] = (code, cutoff, source, d.index[0].date(),
                                         grid, weeks, marks, zs, zone_note, zone_errors)
        except (ValueError, KeyError, OSError) as exc:
            st.error('未能生成筹码对比。可稍后重试，或用带换手率的前复权日线 CSV。')
            with st.expander('查看原因'):
                st.text(str(exc))
            return
    if 'chips' not in st.session_state:
        st.info('选一只股票，点「生成筹码对比」。默认不使用尚未收完的本周行情。')
        return
    code, cutoff, source, start, grid, weeks, marks, zs, zone_note, zone_errors = st.session_state['chips']
    cur, old, change = comparisons(grid, weeks, marks)
    chip, why = chip_position(cur)
    st.subheader(f"{NAMES.get(code, '演示' if code == 'DEMO' else code)} · 成本分布")
    st.caption(f"{code} ｜ {source} ｜ 日线 {start} 至 {cur['date']:%Y-%m-%d} ｜ 目标周五 {cutoff}")
    if cur['date'].date() < cutoff - timedelta(days=4):
        st.warning('最新行情早于目标周。可能是节假日、停牌或数据延迟，不当作目标周的读数。')
    elif cur['date'].date() != cutoff:
        st.caption('目标周五没有读到该股日线，估算仅截至上面显示的行情日期。')
    if len(old) < 2:
        st.info('历史不足时，只画已有的时点，不拿第一周冒充历史对照。')
    render_reading(zs['tier'], zs['score'], zs['days'], zs['start'], zs['last'],
                   chip, why, cur, change, zone_note)
    if zone_errors:
        with st.expander('查看区位取数原因'):
            st.text('\n'.join(zone_errors))
    a, b = st.columns(2)
    a.metric('最后交易日收盘', f"{cur['close']:.2f} 元")
    b.metric('估算平均成本', f"{cur['mean']:.2f} 元")
    a.metric('估算获利盘占比', f"{cur['profit']:.1f}%")
    b.metric('90% 估算成本区间', f"{cur['p05']:.2f}–{cur['p95']:.2f}")
    st.plotly_chart(chip_plot(grid, weeks, marks), config={'displayModeBar': False, 'scrollZoom': False})
    if change:
        p, prev, now = change
        st.markdown(f"**旧峰价格带占比：{prev:.1f}% → {now:.1f}%**")
        st.caption(f"以约 26 周前的主峰 {p:.2f} 元为中心，上下各 5% 的同一价格带。不代表原持有人留仓。")
    with st.expander('看周线与成本变化', expanded=False):
        st.plotly_chart(trend_plot(weeks), config={'displayModeBar': False, 'scrollZoom': False})
    view = weeks[['date', 'close', 'mean', 'profit', 'p05', 'p95', 'width90']].copy()
    view['date'] = view['date'].dt.strftime('%Y-%m-%d')
    view.columns = ['行情日期', '收盘', '估算平均成本', '估算获利盘%', '成本P05', '成本P95', '相对带宽%']
    view.insert(0, '行情来源', source)
    st.download_button('下载周线估算 CSV', view.round(3).to_csv(index=False).encode('utf-8-sig'),
                       f'筹镜_{code}_{cutoff}.csv', mime='text/csv')
    with st.expander('计算方法与局限'):
        st.write('筹码：使用前复权日线和当日换手率，起始于 2022-01-01（与 V1.0 相同）。按日以同一比例减少旧分布并加入新分布：比例为当日换手率（最多 100%）× 0.85。新分布在当日高低价之间做三角近似，最终按周观察。')
        st.write('筹码位置：获利盘低于 30%，或收盘比估算均成本低至少 5%，记为筹码偏低；获利盘高于 70%，记为筹码偏高；其余为筹码中性。')
        st.write('五档区位：与猎手 V4.2 相同，用更长的前复权收盘价（优先腾讯分页，约 3000 根）。三项为价格分位（500/750 日均值）、RSI135 分位（750 日）、MA250 偏离分位（750 日）。综合分是三项分位的均值。低位：综合分 <20 且至少 75% 的项 ≤35；偏低：<40 且至少 50% ≤35；高位：≥80 且至少 75% ≥65；偏高：≥60 且至少 50% ≥65；否则中性。任一项算不出则为预热。')
        st.write('0.85 是模型假设，不是测得的持仓比例。前复权历史可能被事后调整；筹码还受历史起点和分箱影响。区位用的长序列与筹码用的短序列可能来自不同行情源，收盘价会有很小差别。不能识别持有人、真实成交成本或主力行为，不作买卖信号。')


if __name__ == '__main__':
    main()
