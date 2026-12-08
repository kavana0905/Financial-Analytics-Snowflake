"""Kavana P R | 1BY23CB028 | Financial Analytics CCA."""
import argparse
from getpass import getpass
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mplfinance as mpf
import yfinance as yf
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

TICKERS = {'ADANIENT.NS':'ADANIENT','INDUSINDBK.NS':'INDUSINDBK','HAVELLS.NS':'HAVELLS','RELIANCE.NS':'RELIANCE','ASIANPAINT.NS':'ASIANPAINT','^NSEI':'NSEI','BTC-USD':'BTC_USD'}

def download():
    frames=[]
    for symbol,name in TICKERS.items():
        df=yf.download(symbol,start='2022-11-01',end='2025-11-01',auto_adjust=True,progress=False)
        if df.empty: raise RuntimeError(f'No data for {symbol}')
        if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
        df=df.reset_index()[['Date','Open','High','Low','Close','Volume']]
        df.columns=['trade_date','open','high','low','close','volume']
        df.insert(0,'ticker',name); frames.append(df)
    pd.concat(frames,ignore_index=True).to_csv('all_prices.csv',index=False)

def connect():
    return snowflake.connector.connect(account=input('Account identifier: '),user=input('Username: '),password=getpass('Password: '),role='ACCOUNTADMIN',warehouse='FA_WH',database='FA_DB',schema='MARKET')

def upload(conn):
    df=pd.read_csv('all_prices.csv'); df['trade_date']=pd.to_datetime(df['trade_date']).dt.date
    df.columns=df.columns.str.upper()
    success,_,n,_=write_pandas(conn,df,'ALL_PRICES',database='FA_DB',schema='MARKET',quote_identifiers=False,auto_create_table=True,overwrite=True)
    print('Upload successful:',success,'Rows:',n)

def analyse(conn):
    out=Path('cca_results'); out.mkdir(exist_ok=True)
    def query(sql):
        cur=conn.cursor()
        try:
            cur.execute(sql); return cur.fetch_pandas_all()
        finally: cur.close()
    def view(name): return query(f'SELECT * FROM FA_DB.MARKET.{name}')
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=300); plt.close()
    annual=query('SELECT * FROM FA_DB.MARKET.V_ANNUAL ORDER BY TICKER')
    stocks=annual.TICKER.tolist(); mu=annual.ANNUAL_RETURN.to_numpy(dtype=float)
    cov=view('V_COV').pivot(index='STOCK_1',columns='STOCK_2',values='COVARIANCE').loc[stocks,stocks].to_numpy(dtype=float)
    weights=np.random.default_rng(28).dirichlet(np.ones(len(stocks)),size=200000)
    weights=weights[weights.max(axis=1)<=.45]
    ret=weights@mu; risk=np.sqrt(np.einsum('ij,jk,ik->i',weights,cov,weights)); sharpe=(ret-.068)/risk
    ids=[risk.argmin(),sharpe.argmax()]
    summary=pd.DataFrame(weights[ids],columns=stocks,index=['Minimum Variance','Maximum Sharpe'])
    summary['Return']=ret[ids]; summary['Risk']=risk[ids]; summary['Sharpe']=sharpe[ids]
    summary.to_csv(out/'portfolio_summary.csv'); print('Feasible portfolios:',len(weights)); print(summary)
    highest=summary.loc['Maximum Sharpe',stocks].idxmax(); print('Highest-weight stock:',highest)
    print(query(f"SELECT * FROM FA_DB.MARKET.V_VAR WHERE TICKER='{highest}'"))
    norm=view('V_NORM100'); norm.TRADE_DATE=pd.to_datetime(norm.TRADE_DATE)
    norm.pivot(index='TRADE_DATE',columns='TICKER',values='IDX100').plot(figsize=(12,6)); plt.axhline(100,linestyle='--',color='gray'); plt.title('Normalised Stock Performance (Base 100)'); plt.ylabel('Normalised Price Index'); save('base100.png')
    corr=view('V_CORR').pivot(index='STOCK_1',columns='STOCK_2',values='CORRELATION')
    plt.figure(figsize=(9,7)); sns.heatmap(corr.astype(float),annot=True,fmt='.4f',cmap='coolwarm',vmin=-1,vmax=1,square=True); plt.title('Stock Return Correlation Matrix'); save('correlation.png')
    candle=view('V_CANDLE'); candle.TRADE_DATE=pd.to_datetime(candle.TRADE_DATE); candle=candle.sort_values('TRADE_DATE').set_index('TRADE_DATE'); candle.columns=candle.columns.str.title()
    mpf.plot(candle.astype(float),type='candle',volume=True,style='yahoo',title='Adani Enterprises - October 2025',ylabel='Adjusted Price (INR)',savefig=dict(fname=str(out/'candlestick.png'),dpi=300))
    plt.figure(figsize=(11,7)); sc=plt.scatter(risk*100,ret*100,c=sharpe,cmap='viridis',s=5,alpha=.4); plt.colorbar(sc,label='Sharpe Ratio')
    for i,label,color in zip(ids,summary.index,['red','blue']): plt.scatter(risk[i]*100,ret[i]*100,marker='*',s=350,color=color,label=label)
    plt.axhline(6.8,linestyle='--',color='gray',label='Risk-Free Rate'); plt.xlabel('Annualised Risk (%)'); plt.ylabel('Annualised Log Return (%)'); plt.title('Monte Carlo Portfolio Optimisation'); plt.legend(); save('portfolio_frontier.png')
    rolling=view('V_ROLLING').sort_values('TRADE_DATE'); rolling.TRADE_DATE=pd.to_datetime(rolling.TRADE_DATE)
    plt.figure(figsize=(12,6)); plt.plot(rolling.TRADE_DATE,rolling.ROLL_VOL_30.astype(float)*100,label='30-day Rolling Volatility'); plt.axhline(3.5205,linestyle='--',color='red',label='Overall Daily Volatility'); plt.legend(); plt.ylabel('Daily Volatility (%)'); plt.title('Adani Enterprises - Volatility Clustering'); save('rolling_volatility.png')
    for name in ['V_STATS','V_CORR','V_COV','V_VAR','V_ANNUAL','V_BETA','V_ANOMALIES','V_ROLLING','V_NORM100','V_CANDLE']:
        view(name).to_csv(out/f'{name}.csv',index=False)
    shutil.make_archive('cca_results','zip',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['download','upload','analyse']); args=parser.parse_args()
    if args.stage=='download': download()
    else:
        conn=connect()
        try:
            if args.stage=='upload': upload(conn)
            else: analyse(conn)
        finally: conn.close()
