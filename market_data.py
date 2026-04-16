import yfinance as yf
import datetime 

def get_option_data_call(ticker_symbol, idx_maturity):
    #ticker
    ticker = yf.Ticker(ticker_symbol)

    #récupérer les données de l'option pour une maturité donnée
    opt_date=ticker.options[idx_maturity]
    print(opt_date)
    calls = ticker.option_chain(opt_date).calls#récupérer les données des calls dans un DataFrame pandas
    S0_market = ticker.history(period='1d')['Close'].iloc[-1] #récupérer le prix actuel d'AAPL

    return calls, opt_date,S0_market

def get_market_data(calls, opt_date, S0_market,idx_orderbook):
    #récupérer les paramètres de l'option
    #value en 5 pour éviter de prendre une option trop loin dans la monnaie ou trop proche de la monnaie, sinon la volatilité implicite est très élevée et la méthode de Newton-Raphson ne converge pas
    K_market=calls['strike'].values[idx_orderbook] #récupérer le prix d'exercice de la première option call
    implied_market= calls['impliedVolatility'].values[idx_orderbook] #récupérer la volatilité implicite de la première option call
    
    # fonctionne moyen quand la librairie n'a pas mis à jour les données de l'option, il faut vérifier que les données sont à jour avant de lancer le code
    #C_market=calls['lastPrice'].values[idx_orderbook] #récupérer le prix de marché de la première option call
    
    #on prend le mid : car les MM mettent à jour leur quote en continu
    C_market = (calls['bid'].values[idx_orderbook] + calls['ask'].values[idx_orderbook]) / 2
    maturite = datetime.datetime.strptime(opt_date, "%Y-%m-%d")
    T_market=(maturite - datetime.datetime.today()).days / 365
    
    r=0.045 #taux US
    return K_market, S0_market, T_market, implied_market, C_market, r,calls