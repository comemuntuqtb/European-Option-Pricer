from scipy.stats import norm as norm # cdf fonction de répartion de la loi normale P(Z<=x)
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq #méthode de recherche de racines pour trouver la volatilité implicite, plus robuste que Newton-Raphson, pas besoin de calculer la vega, mais plus lent
from scipy.special import comb #fonction pour calculer les coefficients binomiaux, utilisée dans la formule de la prime d'une option dans le modèle CRR

class Option:
    ############### Défknition de la classe Option ###############
    def __init__(self,K,S0,T,sigma,r,type_option, N=None):
        if sigma <= 0:
            raise ValueError("La volatilité peut pas-etre négative")
        if T <= 0:
            raise ValueError("Le temps à l'échéance doit être positif")
        if type_option not in ['call', 'put']:
            raise ValueError("Le type d'option doit être 'call' ou 'put'")
        if S0 <= 0:
            raise ValueError("Le prix de l'actif sous-jacent doit être positif")
        if K <= 0:
            raise ValueError("Le prix d'exercice doit être positif")
        
        self.K = K
        self.S0 = S0
        self.T = T
        self.sigma = sigma
        self.r = r
        self.type_option = type_option
        
        if N is not None: #nombre de pas en jours
            if N<= 0:
                raise ValueError("Le nombre de pas doit être positif")
            self.N=N
            self.dt=self.T/self.N #pas de temps
            self.u=np.exp(self.sigma * np.sqrt(self.dt)) #up
            self.d=1/self.u #down
            self.q = (np.exp(self.r * self.dt) - self.d) / (self.u - self.d) #probabilité neutre au risque
            self.r_dt = np.exp(self.r * self.dt) - 1  # taux par pas
    
    #sur un vecteur de prix
    def calc_payoff(self, S):
        if self.type_option == 'call':
            payoffs = np.maximum(S-self.K,0)
        else:
            payoffs = np.maximum(self.K-S,0)
        return payoffs

                #####################################
                ############## PRICING ##############
                #####################################
                
################## Méthode discrète - CRR ##################
    #formule de représentation de la prime
    def formuleprimeCRR(self):
        prime= (1/(1+self.r_dt)**self.N)*sum([comb(self.N,i)*(self.q**i)*((1-self.q)**(self.N-i)*self.calc_payoff(self.S0*(self.u**i)*(self.d**(self.N-i)))) for i in range(self.N+1)])
        return prime
    
    def progDynCRR(self):
        
        #initialisation du stock de prix à l'échéance
        STs = np.array([self.S0*(self.u**i)*self.d**(self.N-i) for i in range(self.N+1)])
        #calcul du payoff à l'échéance
        payoffs = self.calc_payoff(STs)
        #principe de Merton pour calculer le prix de l'option à partir du payoff à l'échéance
        Wt = payoffs
        
        #calcul du prix de l'option à l'aide de la programmation dynamique et des parts en actifs et bons sans risques
        for t in range(self.N-1, -1, -1):
            STs = np.array([self.S0*(self.u**i)*self.d**(t-i) for i in range(t+1)])
            alpha_t=np.array([(Wt[i+1]-Wt[i])/(STs[i]*(self.u-self.d)) for i in range(len(STs))])
            beta_t=np.array([(1/(1+self.r_dt))*(self.d*Wt[i+1]-self.u*Wt[i])/(self.d-self.u) for i in range(len(STs))])
            Wt = np.array([(1/(1+self.r_dt))*(self.q*Wt[i+1]+(1-self.q)*Wt[i]) for i in range(len(STs))])
        
        return float(Wt[0]), float(alpha_t[0]),float(beta_t[0])
    
    #calcul des stratégies à chaques instant
    def progDynCRR_strategies(self):
        #initialisation des stratégies et temps
        alpha_t = []
        beta_t = []
        temps = []
        W_t = []
        S_t=[]
        
        STs = np.array([self.S0*(self.u**i)*self.d**(self.N-i) for i in range(self.N+1)])
        payoffs = self.calc_payoff(STs)
        Wt =payoffs
        
        for t in range(self.N-1, -1, -1):
            STs = np.array([self.S0*(self.u**i)*self.d**(t-i) for i in range(t+1)])            
            for i in range (len(STs)):
                S_t.append(STs[i])
                alpha_t.append((Wt[i+1]-Wt[i])/(STs[i]*(self.u-self.d)))
                beta_t.append((1/(1+self.r_dt))*(self.d*Wt[i+1]-self.u*Wt[i])/(self.d-self.u))
                temps.append(t)
                W_t.append((1/(1+self.r_dt))*(self.q*Wt[i+1]+(1-self.q)*Wt[i]))
            Wt=np.array([(1/(1+self.r_dt))*(self.q*Wt[i+1]+(1-self.q)*Wt[i]) for i in range(len(STs))])
            
        return S_t, alpha_t, beta_t,temps, W_t
    
            
    
################## Méthode continue - BS ##################
    #méthode interne / privée pour calculer d1 et d2, utilisées dans plusieurs méthodes
    def _d1_d2(self):
        d1 = ((np.log(self.S0/self.K)+(self.r+0.5*self.sigma**2)*self.T))/(self.sigma*np.sqrt(self.T))
        d2 = d1-self.sigma*np.sqrt(self.T)
        return d1, d2
    
    def black_scholes(self):
        
        d1, d2 = self._d1_d2()
        if self.type_option == 'call':
            price_bs = self.S0*norm.cdf(d1)-self.K*np.exp(-self.r*self.T)*norm.cdf(d2)
        else:
            price_bs = self.K*np.exp(-self.r*self.T)*norm.cdf(-d2)-self.S0*norm.cdf(-d1)
        
        return price_bs
    
    def monte_carlo(self, n_simulations):
        np.random.seed(0)  # Pour la reproductibilité
        
        Z = np.random.normal(0,1, n_simulations) #génération de n_simulations variables aléatoires suivant une loi normale centrée réduite
        WT = np.sqrt(self.T)*Z #calcul de WT qui represente la partie stochastique du prix de l'actif à l'échéance
        ST = self.S0*np.exp((self.r-0.5*self.sigma**2)*self.T+self.sigma*WT) #calcul du prix de l'actif à l'échéance
        
        #calcul du payoff de l'option en fonction de son type
        payoffs = self.calc_payoff(ST)
        
        #actualisation du payoff moyen pour obtenir le prix de l'option
        price_mc = np.exp(-self.r * self.T) * np.mean(payoffs)
        
        #intervalle de confiance à 95% pour l'estimation du prix de l'option
        std_error = np.std(payoffs) / np.sqrt(n_simulations) #écart-type de ta moyenne, à quel point ta moyenne estimée est précise
        borne_inf = price_mc - 1.96 * std_error
        borne_sup = price_mc + 1.96 * std_error
        confidence_interval = [float(borne_inf), float(borne_sup)]
        return price_mc,confidence_interval, payoffs
    
    #delta = N(d1) pour un call et N(d1)-1 pour un put
    def delta(self):
        d1 = self._d1_d2()[0]
        if self.type_option == 'call':
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(-d1)
        return delta
    
    #gamma est la dérivée seconde du prix de l'option par rapport au prix de l'actif sous-jacent$
    def gamma (self):
        d1 = self._d1_d2()[0]
        gamma= norm.pdf(d1)/(self.S0*self.sigma*np.sqrt(self.T))
        return gamma
    
    def vega(self):
        d1= self._d1_d2()[0]
        vega=self.S0*np.sqrt(self.T)*norm.pdf(d1)
        return vega

    def theta(self):
        d1= self._d1_d2()[0]
        d2= self._d1_d2()[1]
        if self.type_option == 'call':
            theta = (-self.S0*norm.pdf(d1)*self.sigma/(2*np.sqrt(self.T))-self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(d2))
        else:
            theta = (self.S0*norm.pdf(d1)*self.sigma/(2*np.sqrt(self.T))+self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(-d2))
        return theta
    
    def rho(self):
        d2= self._d1_d2()[1]
        if self.type_option == 'call':
            rho=self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(d2)
        else:
            rho=-self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(-d2)
        return rho
    
    #méthode pour calculer la volatilité implicite en utilisant la méthode de Newton-Raphson
    def implied_vol_newton_raphson(self,C_market):
        tolerance = 1e-6
        max_iterations = 1000
        sigma_estimate = self.sigma #initialisation de l'estimation de la volatilité à la volatilité actuelle de l'option
        sigma_og = self.sigma #sauvegarde de la volatilité initiale
        
        for i in range(max_iterations):
            self.sigma = sigma_estimate
            price_estimate = self.black_scholes()
            vega_estimate = self.vega()
            price_diff = price_estimate - C_market
            
            if abs(price_diff) < tolerance: #si la différence entre le prix estimé et le prix de marché est inférieure à la tolérance, on considère que l'estimation est suffisamment précise
                self.sigma = sigma_og #restauration de la volatilité initiale
                return sigma_estimate
            
            if abs(vega_estimate) < 1e-10: #pour éviter la division par zéro
                self.sigma = sigma_og #restauration de la volatilité initiale
                raise ValueError("Vega est trop petit, le processus de Newton-Raphson peut ne pas converger.")
            
            sigma_estimate =sigma_estimate - (price_diff / vega_estimate)
        
        self.sigma = sigma_og #restauration de la volatilité initiale
        return sigma_estimate 
    
    #méthode pour calculer la volatilité implicite en utilisant la méthode de Brent
    def implied_vol_brent(self, C_market):
        sigma_og = self.sigma
        
        # #chercher le 0 entre fmin et fmax
        # self.sigma = 1e-6
        # print("f(a) =", self.black_scholes() - C_market)
        # self.sigma = 5.0
        # print("f(b) =", self.black_scholes() - C_market)
        
        self.sigma = sigma_og
        def objective(sigma):
            self.sigma = sigma
            return self.black_scholes() - C_market
        
        try:
            result = brentq(objective, 1e-6, 5.0)
        finally:
            self.sigma = sigma_og
        
        return result   

    #comparaison des volatilités implicites obtenues par les deux méthodes
    def compared_implied_vols(self, C_market):
        iv_newton_raphson = self.implied_vol_newton_raphson(C_market)
        iv_brent = self.implied_vol_brent(C_market)
        
        print(f"Volatilité implicite (Newton-Raphson) : {iv_newton_raphson:.6f}")
        print(f"Volatilité implicite (Brent) : {iv_brent:.6f}")