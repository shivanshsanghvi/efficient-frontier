import numpy as np
import pandas as pd
import yfinance as yf
import datetime as dt
import scipy.optimize as sc
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objects as go

TRADING_DAYS = 252
STOCK_LENGTH = 0

# ---------- Data ----------


def get_data(stocks, start, end):
    prices = yf.download(stocks, start=start, end=end)['Close']
    returns = prices.pct_change().dropna(how='all')
    mean_returns = returns.mean()   # daily mean
    cov_matrix = returns.cov()      # daily covariance
    return mean_returns, cov_matrix

# ---------- Portfolio Metrics ----------


def portfolio_performance(weights, mean_returns, cov_matrix):
    weights = np.array(weights)
    annual_return = np.sum(mean_returns * weights) * TRADING_DAYS
    annual_std = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights)) * TRADING_DAYS)
    return annual_return, annual_std


def portfolio_variance(weights, cov_matrix):
    return np.dot(weights.T, np.dot(cov_matrix, weights)) * TRADING_DAYS


def negative_sharpe(weights, mean_returns, cov_matrix, risk_free=0):
    ret, std = portfolio_performance(weights, mean_returns, cov_matrix)
    if std == 0:
        return 1e6
    return - (ret - risk_free) / std

# ---------- Optimization ----------


def optimize_portfolio(mean_returns, cov_matrix, objective, target=None, risk_free=0, bounds=(0, 1)):
    n = len(mean_returns)
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    if objective == 'target_return':
        constraints.append({'type': 'eq', 'fun': lambda x: portfolio_performance(
            x, mean_returns, cov_matrix)[0] - target})

        def func(w): return portfolio_variance(w, cov_matrix)
    elif objective == 'max_sharpe':
        def func(w): return negative_sharpe(
            w, mean_returns, cov_matrix, risk_free)
    elif objective == 'min_var':
        def func(w): return portfolio_variance(w, cov_matrix)
    else:
        raise ValueError("Invalid objective")
    bounds_tuple = tuple(bounds for _ in range(n))
    x0 = np.ones(n)/n
    res = sc.minimize(func, x0, method='SLSQP',
                      bounds=bounds_tuple, constraints=constraints)
    return res

# ---------- Efficient Frontier ----------


def efficient_frontier(mean_returns, cov_matrix, n_points=40):
    max_sr_res = optimize_portfolio(mean_returns, cov_matrix, 'max_sharpe')
    min_var_res = optimize_portfolio(mean_returns, cov_matrix, 'min_var')

    min_r, _ = portfolio_performance(min_var_res.x, mean_returns, cov_matrix)
    max_r, _ = portfolio_performance(max_sr_res.x, mean_returns, cov_matrix)
    target_returns = np.linspace(min_r, max_r, n_points)

    results = []
    for r_target in target_returns:
        res = optimize_portfolio(
            mean_returns, cov_matrix, 'target_return', target=r_target)
        if res.success:
            r, s = portfolio_performance(res.x, mean_returns, cov_matrix)
            results.append((r, s, res.x))
    ef_df = pd.DataFrame(results, columns=['Return', 'Volatility', 'Weights'])
    ef_df.sort_values('Volatility', inplace=True)
    ef_df.reset_index(drop=True, inplace=True)
    return ef_df, max_sr_res, min_var_res

# ---------- Build Graph & Table ----------


def build_graph_table(ef_df, max_sr_res, min_var_res, mean_returns, cov_matrix):
    r_max, s_max = portfolio_performance(
        max_sr_res.x, mean_returns, cov_matrix)
    r_min, s_min = portfolio_performance(
        min_var_res.x, mean_returns, cov_matrix)

    # Graph
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ef_df['Volatility']*100, y=ef_df['Return']*100,
                             mode='lines', name='Efficient Frontier', line=dict(color='black', width=3)))
    fig.add_trace(go.Scatter(x=[s_max*100], y=[r_max*100],
                             mode='markers', name='Max Sharpe',
                             marker=dict(color='green', size=12, line=dict(width=2, color='black'))))
    fig.add_trace(go.Scatter(x=[s_min*100], y=[r_min*100],
                             mode='markers', name='Min Variance',
                             marker=dict(color='red', size=12, line=dict(width=2, color='black'))))
    fig.update_layout(title='Efficient Frontier',
                      xaxis_title='Annualised Volatility (%)',
                      yaxis_title='Annualised Return (%)',
                      width=700, height=600)

    # Table
    weights_df = pd.DataFrame(ef_df['Weights'].tolist(), columns=[
                              f"{s}_weight" for s in mean_returns.index])
    weights_df = weights_df * 100

    # Multiply only Return and Volatility by 100
    ret_vol_df = ef_df[['Return', 'Volatility']] * 100
    # Concatenate scaled Return and Volatility with unscaled weights
    table_df = pd.concat([ret_vol_df, weights_df], axis=1)

    # Format all numeric columns as strings with 5 decimal places and '%' symbol
    for col in table_df.columns:
        if pd.api.types.is_numeric_dtype(table_df[col]):
            table_df[col] = table_df[col].apply(lambda x: f"{x:.3f}%")

    table_fig = go.Figure(data=[go.Table(
        header=dict(values=list(table_df.columns),
                    fill_color='darkblue', font=dict(color='white', size=12), align='center'),
        cells=dict(values=[table_df[c] for c in table_df.columns],
                   fill_color='lightblue', align='center'))
    ])
    global STOCK_LENGTH
    table_fig.update_layout(
        title='Portfolio Allocations', width=(STOCK_LENGTH*200 + 400), height=600)
    return fig, table_fig


# ---------- Dash App ----------
app = Dash(__name__)
app.layout = html.Div([
    html.H2("Dynamic Efficient Frontier"),
    html.Div([
        html.Label("Enter stock tickers (comma separated):"),
        dcc.Input(id='stock-input', type='text',
                  value='AAPL,MSFT,TSLA', style={'width': '400px'}),
        html.Button('Submit', id='submit-button', n_clicks=0)
    ], style={'padding': '10px'}),
    html.Div([
        dcc.Graph(id='ef-graph', style={'flex': '1', 'minWidth': '1000px'}),
        dcc.Graph(id='ef-table', style={'flex': '1', 'minWidth': '500px'})
    ], style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap'})
])


@app.callback(
    Output('ef-graph', 'figure'),
    Output('ef-table', 'figure'),
    Input('submit-button', 'n_clicks'),
    Input('stock-input', 'value')
)
def update_output(n_clicks, stock_input):
    global STOCK_LENGTH
    stock_list = [s.strip() for s in stock_input.split(',')]
    STOCK_LENGTH = len(stock_list)
    end_date = dt.datetime.now()
    start_date = end_date - dt.timedelta(days=365)
    mean_returns, cov_matrix = get_data(stock_list, start_date, end_date)
    ef_df, max_sr_res, min_var_res = efficient_frontier(
        mean_returns, cov_matrix)
    graph_fig, table_fig = build_graph_table(
        ef_df, max_sr_res, min_var_res, mean_returns, cov_matrix)
    return graph_fig, table_fig


if __name__ == '__main__':
    app.run(debug=True)
