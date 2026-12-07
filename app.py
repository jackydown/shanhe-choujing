import io
import re
from datetime import datetime, timedelta, timezone
from threading import Lock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

CN = timezone(timedelta(hours=8))
START = '2022-01-01'
COL = ['日期','开盘','最高','最低','收盘','换手率']
NAMES = {'000021':'深科技','300346':'南大光电','300655':'晶瑞电材',
         '600519':'贵州茅台','000001':'平安银行','300750':'宁德时代'}
CODE = re.compile(r'(?:000|001|002|003|300|301|600|601|603|605|688)\d{3}')
BS_LOCK = Lock()
GRID_LOG_STEP = np.log1p(.005)

def latest_week(now=None):
    now = now or datetime.now(CN)
    d = now.date()
    fri = d - timedelta(days=(d.weekday()-4)%7)
    if d == fri and (now.hour, now.minute) < (16, 0):
        fri -= timedelta(days=7)
    return fri

def clean(raw, cutoff):
    if not set(COL).issubset(raw.columns):
        raise ValueError('缺少字段：' + '、'.join(c for c in COL if c not in raw.columns))
    d = raw[COL].copy()
    d['日期'] = pd.to_datetime(d['日期'], format='%Y-%m-%d', errors='raise').dt.normalize()
    if d['日期'].isna().any() or d['日期'].duplicated().any():
        raise ValueError('包含空日期或重复日线。')
    d = d.loc[d['日期'].between(pd.Timestamp(START),pd.Timestamp(cutoff))].sort_values('日期').set_index('日期')
    if len(d)<40:
        raise ValueError('可计算的日线不足 40 根。')
    for k in COL[1:]:
        d[k]=pd.to_numeric(d[k],errors='coerce')
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError('价格或换手率有缺失；不能把缺失换手率当作 0。')
    if (d[['开盘','最高','最低','收盘']]<=0).any().any() or (d['换手率']<0).any() or (d['换手率']>1000).any():
        raise ValueError('存在非正的前复权价格或异常换手率。')
    if (d['最高']<d[['开盘','最低','收盘']].max(axis=1)).any() or (d['最低']>d[['开盘','收盘']].min(axis=1)).any():
        raise ValueError('开高低收数据不一致。')
    return d

def from_csv(upload, code, cutoff):
    if len(upload)>2*1024*1024:
        raise ValueError('CSV 不应超过 2 MB。')
    d=pd.read_csv(io.BytesIO(upload),dtype={'代码':str},encoding='utf-8-sig')
    if not {'代码','复权'}.issubset(d.columns) or not d['代码'].eq(code).all() or not d['复权'].eq('前复权').all():
        raise ValueError('CSV 必须是所选股票的前复权日线，且含「代码」「复权」两列。')
    return clean(d,cutoff)

def eastmoney(code, cutoff):
    import akshare as ak
    return ak.stock_zh_a_hist_em(symbol=code,period='daily',start_date=START.replace('-',''),
                               end_date=cutoff.strftime('%Y%m%d'),adjust='qfq')

def sina(code, cutoff):
    import akshare as ak
    symbol=('sh' if code.startswith('6') else 'sz')+code
    f=ak.stock_zh_a_hist_sina(symbol=symbol,start_date=START.replace('-',''),
                             end_date=cutoff.strftime('%Y%m%d'),adjust='qfq')
    f=f.rename(columns=dict(zip(['date','open','high','low','close','turnover'],COL)))
    # This endpoint reports turnover as a fraction, unlike the Eastmoney endpoint.
    f['换手率']=pd.to_numeric(f['换手率'],errors='coerce')*100
    return f

def baostock_data(code,cutoff):
    import baostock as bs
    symbol=('sh.' if code.startswith('6') else 'sz.')+code
    with BS_LOCK:
        login=bs.login()
        if login.error_code!='0':
            raise ValueError('无法连接 BaoStock。')
        try:
            q=bs.query_history_k_data_plus(symbol,'date,open,high,low,close,turn,tradestatus',
                    start_date=START,end_date=str(cutoff),frequency='d',adjustflag='2')
            if q.error_code!='0':
                raise ValueError(q.error_msg)
            out=[]
            while q.next():
                row=q.get_row_data()
                if row[-1]=='1':
                    out.append(row[:-1])
            if q.error_code!='0':
                raise ValueError(q.error_msg)
        finally:
            bs.logout()
    return pd.DataFrame(out,columns=COL)

@st.cache_data(ttl=900,show_spinner=False,max_entries=64)
def online(code,cutoff):
    errors=[]
    candidates=[]
    for label, provider in [('新浪 / AKShare',sina),('东方财富 / AKShare',eastmoney),('BaoStock',baostock_data)]:
        try:
            d=clean(provider(code,cutoff),cutoff)
            if d.index[-1].date()>=cutoff-timedelta(days=4):
                return d,label
            candidates.append((d,label))
            errors.append(f'{label}：最新一根为 {d.index[-1].date()}')
        except Exception as e:
            errors.append(f'{label}：{str(e)[:180]}')
    if candidates:
        return max(candidates,key=lambda x:x[0].index[-1])
    raise ValueError('\n'.join(errors))

def deposit(grid, low, high, middle):
    w=np.zeros(len(grid))
    ix=np.flatnonzero((grid>low)&(grid<high))
    if len(ix):
        x=grid[ix]
        w[ix]=np.minimum((x-low)/max(middle-low,1e-12),(high-x)/max(high-middle,1e-12))
    if not np.isfinite(w.sum()) or w.sum()<=0:
        w[:]=0
        w[int(np.argmin(abs(grid-middle)))]=1
    return w/w.sum()

def simulate(d, decay=.85):
    lk=np.floor(np.log(d['最低'].min())/GRID_LOG_STEP)
    hk=np.ceil(np.log(d['最高'].max())/GRID_LOG_STEP)
    if hk-lk>4500:
        raise ValueError('历史价格跨度异常大，请检查复权、单位或错误报价。')
    grid=np.exp(np.arange(lk,hk+1)*GRID_LOG_STEP)
    chips=None
    marks=[]
    weeks=[]
    for week,g in d.groupby(d.index.to_period('W-FRI')):
        for row in g.itertuples(index=False,name=None):
            o,h,l,c,t=row
            w=float(np.clip(t/100,0,1))*decay
            if w==0:
                continue
            dist=deposit(grid,l,h,(o+h+l+c)/4)
            chips=dist if chips is None else (1-w)*chips+w*dist
        if chips is None:
            continue
        c=float(g['收盘'].iloc[-1])
        cum=np.cumsum(chips)
        lo,hi=grid[np.minimum(np.searchsorted(cum,[.05,.95]),len(grid)-1)]
        weeks.append(dict(date=g.index[-1],week=week.end_time.normalize(),open=g['开盘'].iloc[0],
             high=g['最高'].max(),low=g['最低'].min(),close=c,mean=float(grid@chips),
             profit=float(chips[grid<=c].sum()*100),p05=lo,p95=hi,
             width90=(hi-lo)/(hi+lo)*100))
        marks.append(chips.copy())
    if not marks:
        raise ValueError('本段换手率一直为 0，无法估算成本分布。')
    return grid,pd.DataFrame(weeks),marks

def comparisons(grid,weeks,marks):
    now=weeks.iloc[-1]
    old={}
    for label,n in [('约13周前',13),('约26周前',26)]:
        dates=np.flatnonzero(weeks['week'].le(now['week']-pd.Timedelta(weeks=n)).to_numpy())
        if dates.size:
            i=int(dates[-1])
            old[label]=(weeks.iloc[i],marks[i])
    change=None
    if '约26周前' in old:
        r,m=old['约26周前']
        peak=grid[np.argmax(m)]
        mask=(grid>=peak*.95)&(grid<=peak*1.05)
        change=(peak, float(m[mask].sum()*100), float(marks[-1][mask].sum()*100))
    return now,old,change

def chip_plot(grid,weeks,marks):
    cur,old,_=comparisons(grid,weeks,marks)
    latest=marks[-1]*100
    fig=go.Figure()
    fig.add_bar(x=grid,y=latest,width=grid*.0048,name=f"当前 · {cur['date']:%m-%d}",
                marker_color=np.where(grid<=cur['close'],'#38bda9','#6b86b5'),
                hovertemplate='价格 %{x:.2f}<br>估算占比 %{y:.2f}%<extra></extra>')
    for (label,(r,h)),color,dash in zip(old.items(),['#edaa35','#ae91fa'],['dash','dot']):
        fig.add_scatter(x=grid,y=h*100,name=f"{label} · {r['date']:%Y-%m-%d}",
                        line=dict(color=color,dash=dash,width=2),
                        hovertemplate='价格 %{x:.2f}<br>估算占比 %{y:.2f}%')
    active=np.flatnonzero(np.max(np.vstack([latest]+[m*100 for _,m in old.values()]),axis=0)>.005)
    if active.size:
        fig.update_xaxes(range=[grid[active[0]]*.96,grid[active[-1]]*1.04])
    fig.add_vline(x=cur['close'],line_color='#c7d2de',line_dash='dash')
    fig.update_layout(height=355,dragmode=False,margin=dict(l=8,r=8,t=10,b=8),
                      legend=dict(orientation='h',y=-.25),xaxis_title='前复权价格（元）',yaxis_title='估算占比 %')
    return fig

def trend_plot(weeks):
    w=weeks.tail(104)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=(.68,.32),vertical_spacing=.08)
    fig.add_trace(go.Candlestick(x=w.date,open=w.open,high=w.high,low=w.low,close=w.close,
             increasing_line_color='#e66b72',decreasing_line_color='#39b6a1',name='周线'),row=1,col=1)
    fig.add_scatter(x=w.date,y=w['mean'],name='估算平均成本',line_color='#edaa35',row=1,col=1)
    fig.add_scatter(x=w.date,y=w.profit,name='估算获利盘占比',line_color='#55c3b4',row=2,col=1)
    fig.update_layout(height=460,dragmode=False,margin=dict(l=8,r=8,t=10,b=8),legend=dict(orientation='h',y=-.17))
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_yaxes(range=[0,100],ticksuffix='%',row=2,col=1)
    return fig

def demo_prices(cutoff):
    dates=pd.bdate_range(end=pd.Timestamp(cutoff),periods=220)
    t=np.arange(len(dates))
    c=20+.023*t+np.sin(t/13.0)*2+.4*np.cos(t*.53)
    return pd.DataFrame({'开盘':c-.07,'最高':c+.32,'最低':c-.33,
                         '收盘':c,'换手率':2.0+1.5*np.cos(t*.18)},index=dates)


def main():
    st.set_page_config(page_title='山河筹镜 V1.0',layout='centered')
    st.title('山河筹镜')
    st.caption('V1.0 ｜ 周线筹码观察 · 模型估算，不是持仓实录')
    st.write('比较同一只股票的成本分布有没有上移、下移或收窄。')
    picks={'深科技 000021':'000021','南大光电 300346':'300346','晶瑞电材 300655':'300655','输入其他代码':''}
    with st.form('load'):
        selected=st.selectbox('常用股票',list(picks))
        custom=st.text_input('其他沪深代码（填了优先用）',placeholder='例如 600519',max_chars=6)
        with st.expander('行情日期与备用 CSV'):
            end=st.date_input('截至哪一周（选该周周五）',latest_week(),min_value=pd.Timestamp('2022-07-01').date(),max_value=latest_week())
            uploaded=st.file_uploader('前复权日线 CSV（可选）')
            st.caption('字段：日期、开盘、最高、最低、收盘、换手率、代码、复权。换手率填百分数：3.2 表示 3.2%。')
        run=st.form_submit_button('生成筹码对比',type='primary')
    demo=st.button('先看演示（模拟数据）')
    if demo:
        cutoff=latest_week()
        d=demo_prices(cutoff)
        grid,weeks,marks=simulate(d)
        st.session_state['chips']=('DEMO',cutoff,'模拟数据 · 非真实行情',d.index[0].date(),grid,weeks,marks)
    if run:
        st.session_state.pop('chips',None)
        code=custom.strip() or picks[selected]
        if not CODE.fullmatch(code):
            st.error('请输入一只有效的沪深 A 股六位代码。')
            return
        cutoff=end-timedelta(days=(end.weekday()-4)%7)
        try:
            with st.spinner('读取日线并计算周末成本分布…'):
                if uploaded is not None:
                    d,source=from_csv(uploaded.getvalue(),code,cutoff),'手动 CSV'
                else:
                    d,source=online(code,cutoff)
                grid,weeks,marks=simulate(d)
            st.session_state['chips']=(code,cutoff,source,d.index[0].date(),grid,weeks,marks)
        except (ValueError, KeyError, OSError) as exc:
            st.error('未能生成筹码对比。可稍后重试，或用带换手率的前复权日线 CSV。')
            with st.expander('查看原因'):
                st.text(str(exc))
            return
    if 'chips' not in st.session_state:
        st.info('选一只股票，点「生成筹码对比」。默认不使用尚未收完的本周行情。')
        return
    code,cutoff,source,start,grid,weeks,marks=st.session_state['chips']
    cur,old,change=comparisons(grid,weeks,marks)
    st.subheader(f"{NAMES.get(code,'演示' if code=='DEMO' else code)} · 成本分布")
    st.caption(f"{code} ｜ {source} ｜ 日线 {start} 至 {cur['date']:%Y-%m-%d} ｜ 目标周五 {cutoff}")
    if cur['date'].date()<cutoff-timedelta(days=4):
        st.warning('最新行情早于目标周。可能是节假日、停牌或数据延迟，不当作目标周的读数。')
    elif cur['date'].date() != cutoff:
        st.caption('目标周五没有读到该股日线，估算仅截至上面显示的行情日期。')
    if len(old)<2:
        st.info('历史不足时，只画已有的时点，不拿第一周冒充历史对照。')
    a,b=st.columns(2)
    a.metric('最后交易日收盘',f"{cur['close']:.2f} 元")
    b.metric('估算平均成本',f"{cur['mean']:.2f} 元")
    a.metric('估算获利盘占比',f"{cur['profit']:.1f}%")
    b.metric('90% 估算成本区间',f"{cur['p05']:.2f}–{cur['p95']:.2f}")
    st.plotly_chart(chip_plot(grid,weeks,marks),config={'displayModeBar':False,'scrollZoom':False})
    if change:
        p,prev,now=change
        st.markdown(f"**旧峰价格带占比：{prev:.1f}% → {now:.1f}%**")
        st.caption(f"以约 26 周前的主峰 {p:.2f} 元为中心，上下各 5% 的同一价格带。不代表原持有人留仓。")
    with st.expander('看周线与成本变化',expanded=False):
        st.plotly_chart(trend_plot(weeks),config={'displayModeBar':False,'scrollZoom':False})
    view=weeks[['date','close','mean','profit','p05','p95','width90']].copy()
    view['date']=view['date'].dt.strftime('%Y-%m-%d')
    view.columns=['行情日期','收盘','估算平均成本','估算获利盘%','成本P05','成本P95','相对带宽%']
    view.insert(0,'行情来源',source)
    st.download_button('下载周线估算 CSV',view.round(3).to_csv(index=False).encode('utf-8-sig'),
                       f'筹镜_{code}_{cutoff}.csv',mime='text/csv')
    with st.expander('计算方法与局限'):
        st.write('使用前复权日线和当日换手率。按日以同一比例减少旧分布并加入新分布：比例为当日换手率（最多 100%）× 0.85。新分布在当日高低价之间做三角近似，最终按周观察。')
        st.write('0.85 是模型假设，不是测得的持仓比例。前复权历史可能被事后调整；指标也受历史起点和分箱影响。不能识别持有人、真实成交成本或主力行为，不作买卖信号。')

if __name__=='__main__':
    main()
