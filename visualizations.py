from option import Option

import matplotlib.pyplot as plt
import numpy as np
import datetime
from market_data import get_option_data_call, get_market_data

############ CRR - PLOTS ##########
def plot_arbres(option):
        for t in range (option.N, -1, -1):
            STs = np.array([option.S0*(option.u**i)*option.d**(t-i) for i in range(t+1)])
            plt.plot(STs, t*np.ones(len(STs)),'or')
        plt.title("Cours de l'actif")
        plt.show()
            
def plot_Wt_alpha_betas(option):
    S_t, alpha_t, beta_t,temps, W_t= option.progDynCRR_strategies()
    
    #savoir si on est ITM, OTM ou ATM
    tk=np.linspace(0, option.N, option.N)
    Kh=[option.K/option.u**(option.N-t) for t in tk]
    Kb=[option.K/option.d**(option.N-t) for t in tk]
    
    #signe beta en positif pour mettre du sens au graphique
    Dette=-np.asarray(beta_t)
    #définition des dictionnaires pour le scatter
    dataA = {'x': S_t,

        'y': temps,

        'color': alpha_t}

    dataB = {'x': S_t,

            'y': temps,

            'color': Dette}

    dataW = {'x': S_t,

            'y': temps,

        'color': W_t}

    plt.figure(1,(20,10))
    plt.subplot(2, 2, 1)
    plt.scatter('x', 'y', c='color', data=dataA)
    plt.plot(Kb,tk,'--k')
    plt.plot(Kh,tk,'--k')
    plt.colorbar()
    plt.title('Actifs sous-jacent')

    plt.subplot(2, 2, 2)
    plt.scatter('x', 'y', c='color', data=dataB)
    plt.plot(Kb,tk,'--k')
    plt.plot(Kh,tk,'--k')
    plt.colorbar()
    plt.title('Dettes (-beta)')
     
    plt.subplot(2, 2, 3)
    plt.scatter('x', 'y', c='color', data=dataW)
    plt.plot(Kb,tk,'--k')
    plt.plot(Kh,tk,'--k')
    plt.colorbar()
    plt.title('Valeur du portefeuille')
    
    plt.show()
    
def plotprimeVS_SO_N(option):
    S0s=np.linspace(0.01,1.6*option.K,500)
    
    #sauvegarde de S0 et N
    S0_og=option.S0
    N_og = option.N
    
    #on itère à plusieurs N
    N_list=[N_og//2, N_og, N_og*4]
    all_primes = [] 
    
    #calcul des primes pour différents temps et différentes valeurs de S0
    for N in N_list:   
        option.N=N
        prime_list=[]
        for S0 in S0s:
            option.S0=S0
            prime, _, _ = option.progDynCRR()
            prime_list.append(prime)
        all_primes.append(prime_list)
    
    
    plt.figure(4,(8,6))
    plt.plot(S0s,all_primes[0],'-',label='après '+str(N_list[0])+' pas')
    plt.plot(S0s,all_primes[2],'-',label='après '+str(N_list[2])+' pas')
    
    
    #réinitialisation de S0 et N
    option.S0=S0_og
    option.N= N_og
    
    #calcul du payoff et prime à S0 et N initial
    payoff=option.calc_payoff(S0s)
    prime, _, _ = option.progDynCRR()
    
    #plots du payoff et prime
    plt.plot(S0s,all_primes[1],'--k', label = 'après '+str(N_list[1])+' pas')
    plt.plot(S0s,payoff, '--r', label='payoff')
    
    #plot du point de la prime initial
    plt.plot(option.S0,prime,'or')    
    plt.legend()
    plt.show()

def plotconvergenceBS_CRR():
        optionBS = Option(K=150, S0=100, T=1, sigma =0.2, r=0.05, type_option='call')
        
        N_list = [25, 50, 100, 200, 500,1000]

        options_crr = []
        for N in N_list:
                dt = optionBS.T / N
                u = np.exp(optionBS.sigma * np.sqrt(dt))
                d = np.exp(-optionBS.sigma * np.sqrt(dt))
                option_crr = Option(K=optionBS.K, S0=optionBS.S0, T=optionBS.T, sigma=optionBS.sigma, r=optionBS.r, type_option=optionBS.type_option, N=N)
                options_crr.append(option_crr)
         
        #calcul des primes
        prime_bs=optionBS.black_scholes()
        primes_CRR=[]
        for option in options_crr:
                primes_CRR.append(option.progDynCRR()[0])
                
        plt.axhline(y=prime_bs, color='r', linestyle='--', label='Black-Scholes')    
        plt.plot(N_list,primes_CRR,label='Convergence CRR prime',marker='o')
        plt.legend()
        plt.show()
    

############ BS - PLOTS PAYOFF ET CONVERGENCE ############
def plot_payoff(option,S_min,S_max,n_points):
    S=np.linspace(S_min,S_max,n_points)
    payoffs=option.calc_payoff(S)
    plt.plot(S,payoffs)
    plt.xlabel('Prix de l\'actif sous-jacent à l\'échéance')
    plt.ylabel('Payoff')
    plt.axvline(x=option.K, color='r', linestyle='--', label=f'K = {option.K:.2f}')

    plt.title('Payoff de l\'option')
    plt.show()
    
def plot_convergence(option):
    price_bs = option.black_scholes()
    n_simulations = [100, 1000, 10000, 50000, 100000]
    price_mcs=[]
    confidence_intervals=[]
    
    results = [option.monte_carlo(n) for n in n_simulations]
    price_mcs = [r[0] for r in results]
    confidence_intervals = [r[1] for r in results]
    
    plt.plot(n_simulations, price_mcs, label='Monte Carlo', marker='o')
    plt.fill_between(n_simulations, [ci[0] for ci in confidence_intervals], [ci[1] for ci in confidence_intervals], color='gray', alpha=0.2, label='Intervalle de confiance à 95%')
    plt.axhline(y=price_bs, color='r', linestyle='--', label='Black-Scholes')
    plt.xscale('log')
    plt.xlabel('Nombre de simulations (log scale)')
    plt.ylabel('Prix de l\'option')
    plt.title('Comparaison du prix de l\'option : Monte Carlo vs Black-Scholes')
    plt.legend()
    plt.grid()
    plt.show()
    
def plot_bs_mc_vs_sigma(option, sigma_min, sigma_max,n_points):
    sigmas = np.linspace(sigma_min,sigma_max,n_points)
    prices_bs = []
    prices_m = []
    sigma_og= option.sigma #sauvegarde de la volatilité initiale
    for sigma in sigmas:
        option.sigma = sigma
        price_bs = option.black_scholes()
        prices_bs.append(price_bs)
        
        price_mc = option.monte_carlo(n_simulations=100000)[0]
        prices_m.append(price_mc)
    option.sigma = sigma_og #restauration de la volatilité initiale
        
    plt.plot(sigmas, prices_bs, label='Black-Scholes')
    plt.plot(sigmas, prices_m, label='Monte Carlo')
    plt.xlabel('Volatilité')
    plt.ylabel('Prix de l\'option')
    plt.title('Prix de l\'option en fonction de la volatilité')
    plt.grid()
    plt.show()
    
def plot_bs_mc_vs_K(option, K_min, K_max, n_points):
    Ks = np.linspace(K_min, K_max, n_points)
    prices_bs = []
    prices_m = []
    K_og= option.K #sauvegarde de la volatilité initiale
    for K in Ks:
        option.K = K
        price_bs = option.black_scholes()
        prices_bs.append(price_bs)
        
        price_mc = option.monte_carlo(n_simulations=100000)[0]
        prices_m.append(price_mc)
    option.K = K_og #restauration de la volatilité initiale
        
    plt.plot(Ks, prices_bs, label='Black-Scholes')
    plt.plot(Ks, prices_m, label='Monte Carlo')
    plt.xlabel('Prix d’exercice')
    plt.ylabel('Prix de l\'option')
    plt.title('Prix de l\'option en fonction du prix d’exercice')
    plt.grid()
    plt.show()
    
def plot_bs_mc_vs_T(option, T_min, T_max, n_points):
    Ts = np.linspace(T_min, T_max, n_points)
    prices_bs = []
    prices_m = []
    T_og= option.T #sauvegarde de la volatilité initiale
    for T in Ts:
        option.T = T
        price_bs = option.black_scholes()
        prices_bs.append(price_bs)
        
        price_mc = option.monte_carlo(n_simulations=100000)[0]
        prices_m.append(price_mc)
    option.T = T_og #restauration de la volatilité initiale
        
    plt.plot(Ts, prices_bs, label='Black-Scholes')
    plt.plot(Ts, prices_m, label='Monte Carlo')
    plt.xlabel('Temps à l\'échéance')
    plt.ylabel('Prix de l\'option')
    plt.title('Prix de l\'option en fonction du temps à l\'échéance')
    plt.grid()
    plt.show()

def plot_distribution_payoff(option):
    payoffs=option.monte_carlo(n_simulations=100000)[2]
    
    #bins le nombre de barres dans l'histogramme, density=True pour normaliser l'histogramme et obtenir une densité de probabilité, alpha pour la transparence des barres, color pour la couleur des barres
    plt.hist(payoffs,bins=100, density=True, alpha=0.6, color='g')
    plt.xlabel('Payoff')
    plt.ylabel('Densité de probabilité')
    plt.title('Distribution des payoffs de l\'option')
    plt.grid()
    plt.show()

#plot de la volatilité implicite en fonction du prix d'exercice
#en paramètre : les données de marché des options, la date de maturité choisie, le prix actuel de l'actif sous-jacent
def plot_iv_K(calls, opt_date, S0_market):
    # Trouver l'index du strike un peu en dessous de S0
    idx = (calls['strike'] +5 - S0_market).abs().argmin()
    
    #ne pas prendre les val extrêmes
    calls_valid = calls.iloc[idx:]
    mask_bid_valid = calls_valid['bid'].values > 0.1
    calls_valid = calls_valid[mask_bid_valid]
    strikes_valid = calls_valid['strike'].values

    sigma_brents = []

    for row in calls_valid.iterrows():
        K_market, S0_market, T_market, implied_market, C_market, r ,calls= get_market_data(calls, opt_date, S0_market, row[0])
        implied_option_i = Option(K=K_market, S0=S0_market, T=T_market, sigma=0.2, r=r, type_option='call')
        try:
            sigma_brent = implied_option_i.implied_vol_brent(C_market)
            sigma_brents.append(sigma_brent)
        except:
            sigma_brents.append(np.nan)

    plt.plot(strikes_valid, sigma_brents)
    plt.xlabel('Prix d’exercice')
    plt.ylabel('Volatilité implicite')
    plt.title('Volatilité implicite en fonction du prix d’exercice')
    plt.axvline(x=S0_market, color='r', linestyle='--', label=f'S0 = {S0_market:.2f}')
    plt.legend()
    plt.grid()
    plt.show()



####### PLOTS GREEKS ############
def plot_greeks(option):
    deltas = []
    gammas = []
    vegas = []
    thetas = []
    rhos = []
    
    S0_og = option.S0 #sauvegarde du prix de l'actif sous-jacent initial
    sigma_og = option.sigma #sauvegarde de la volatilité initiale
    T_og = option.T #sauvegarde du temps à l'échéance initial
    r_og = option.r #sauvegarde du taux d'intérêt initial
    
    
    for S0 in np.linspace(50, 150, 100):
        option.S0 = S0
        deltas.append(option.delta())
        gammas.append(option.gamma())
    option.S0 = S0_og #restauration du prix de l'actif sous-jacent initial    
    for sigma in np.linspace(0.1, 1, 100):
        option.sigma = sigma
        vegas.append(option.vega())
    option.sigma = sigma_og #restauration de la volatilité initiale
    
    for T in np.linspace(0.1, 2, 100):
        option.T = T
        thetas.append(option.theta())
    option.T = T_og #restauration du temps à l'échéance initial
    for r in np.linspace(0.01, 0.1, 100):
        option.r = r
        rhos.append(option.rho())
    option.r = r_og #restauration du taux d'intérêt initial
    
    plt.figure(figsize=(12, 8))
    #nb de lignes, nb de colonnes, position du subplot
    plt.subplot(2, 3, 1)
    plt.plot(np.linspace(50, 150, 100), deltas, label='Delta')
    plt.title('Delta en fonction de S0')
    plt.xlabel('Prix de l\'actif sous-jacent')
    plt.ylabel('Valeur')

    plt.subplot(2, 3, 2)
    plt.plot(np.linspace(50, 150, 100), gammas, label='Gamma')
    plt.title('Gamma en fonction du prix de S0')
    plt.xlabel('Prix de l\'actif sous-jacent')
    plt.ylabel('Valeur')
    
    plt.subplot(2, 3, 3)       
    plt.plot(np.linspace(0.1, 1, 100), vegas, label='Vega')
    plt.title('Vega en fonction de la volatilité')
    plt.xlabel('Volatilité')
    plt.ylabel('Valeur')
    
    plt.subplot(2, 3, 4)
    plt.plot(np.linspace(0.1, 2, 100), thetas, label='Theta')
    plt.title('Theta en fonction du temps à l\'échéance')
    plt.xlabel('Temps à l\'échéance')
    plt.ylabel('Valeur')
    plt.subplot(2, 3, 5)
    plt.plot(np.linspace(0.01, 0.1, 100), rhos, label='Rho')
    plt.title('Rho en fonction du taux d\'intérêt')
    plt.xlabel('Taux d\'intérêt')
    plt.ylabel('Valeur')
            
    plt.tight_layout()
    plt.show()

        
        
