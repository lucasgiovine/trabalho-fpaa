import numpy as np
from pulp import *
import pandas as pd

# --- 1. Geração de Dados Simulados (SMALL e MEDIUM) ---
def generate_simulated_data(num_assets, num_periods, num_sectors, target_return_multiplier=1.0):
    """Gera dados simulados para ativos, retornos e volumes."""
    
    # 1. Retornos Históricos (r_jt) e Retornos Médios (r_j)
    # Retornos simulados de uma distribuição normal.
    r_jt = np.random.normal(loc=0.02, scale=0.05, size=(num_periods, num_assets))
    r_j = np.mean(r_jt, axis=0)
    
    # 2. Desvios (a_jt)
    # a_jt = r_jt - r_j (diferença entre o retorno no período t e o retorno médio)
    a_jt = r_jt - r_j
    
    # 3. Volume de Negociação (lambda_j) e Média (lambda_ort)
    # Volumes simulados (positivos)
    lambda_j = np.random.uniform(low=50000000, high=200000000, size=num_assets)
    lambda_ort = np.mean(lambda_j)
    
    # 4. Retorno Esperado (rho_M0)
    # O retorno esperado é o retorno médio dos ativos multiplicado por um fator.
    rho_M0 = np.mean(r_j) * target_return_multiplier
    
    # 5. Mapeamento de Setores
    sector_map = {
        i: i % num_sectors for i in range(num_assets)
    }
    
    return r_jt, r_j, a_jt, lambda_j, lambda_ort, rho_M0, sector_map

# --- 2. Otimização de Portfólio (Modelo MAD Chang Modificado) ---
def mad_portfolio_optimization(r_j, a_jt, lambda_j, lambda_ort, rho_M0, sector_map,
                                min_sector_weight_f, min_num_sectors_a):
    
    T = a_jt.shape[0]  # Número de períodos
    N = a_jt.shape[1]  # Número de ativos
    
    M0 = 1.0  # Montante total do investimento (1 Turkish Lira)
    
    # Conjuntos
    assets = range(N)
    periods = range(T)
    sectors = sorted(list(set(sector_map.values())))
    S = len(sectors) # Número total de setores
    
    # Crie o problema de PL
    prob = LpProblem("Portfolio_Optimization_MAD_Chang_Modified", LpMinimize)
    
    # --- Variáveis de Decisão ---
    # x_j: Participação de investimento no ativo j (Contínua)
    x = LpVariable.dicts("x", assets, lowBound=0)
    
    # d_t: Variável auxiliar de desvio absoluto (Contínua)
    d = LpVariable.dicts("d", periods, lowBound=0)
    
    # Z_j: Variável binária do setor j (1 se o setor for excluído, 0 se for incluído) (Binária)
    # O artigo usa Zj=1 para exclusão, para que a restrição de contagem funcione.
    Z = LpVariable.dicts("Z", sectors, cat=LpBinary)
    
    # --- Função Objetivo: Minimizar Risco (Desvio Absoluto) ---
    # Min Z = sum_t ( 2*d_t - sum_j ( a_jt * x_j ) )
    prob += lpSum(2 * d[t] - lpSum(a_jt[t, j] * x[j] for j in assets) for t in periods), "Minimize_Portfolio_Risk"
    
    # --- Restrições ---
    
    # 1. Restrição de Risco (Desvio Absoluto)
    # d_t - sum_j ( a_jt * x_j ) >= 0  para todo t
    for t in periods:
        prob += d[t] - lpSum(a_jt[t, j] * x[j] for j in assets) >= 0, f"Risk_Constraint_d_{t}"
        
    # 2. Restrição de Retorno Esperado (Target)
    # sum_j ( r_j * x_j ) >= rho_M0
    prob += lpSum(r_j[j] * x[j] for j in assets) >= rho_M0, "Expected_Return_Target"
    
    # 3. Restrição de Soma de Pesos (Orçamento)
    # sum_j ( x_j ) = M0
    prob += lpSum(x[j] for j in assets) == M0, "Budget_Constraint"
    
    # 4. Restrição de Volume de Negociação
    # sum_j ( lambda_j * x_j ) >= lambda_ort * M0 (M0=1 aqui)
    prob += lpSum(lambda_j[j] * x[j] for j in assets) >= lambda_ort * M0, "Trading_Volume_Constraint"
    
    # 5. Restrições de Distribuição por Setor/Indústria
    
    # 5a. Restrições de Inclusão/Exclusão e Limite Superior de Peso
    # sum_k ( x_k ) + Z_j <= 1  para cada setor j
    # Isso aplica-se a um setor j, mas a formulação original (Eq. 4) é mais complexa.
    # Usaremos a lógica de que se um setor for selecionado (Z_j=0), a soma dos x_k deve ser <= 1.
    # Se for excluído (Z_j=1), a soma dos x_k deve ser <= 0 (o que garante x_k=0).
    # A restrição dada no artigo é estranha para PLIM: sum_k(x_k) + Z_j <= 1.
    # Usaremos a formulação mais robusta de PLIM, onde M é um número grande.
    # sum_k(x_k) <= M * (1 - Z_j)
    # Aqui, vamos reinterpretar Z_j como uma variável binária para INCLUSÃO (Z_j=1 se o setor for incluído).
    # Z_j = 1 se sum_k(x_k) > 0, Z_j = 0 se sum_k(x_k) = 0.
    
    # REFORMULAÇÃO DA VARIÁVEL BINÁRIA para Z_j = 1 se Setor INCLUÍDO
    Z_incl = LpVariable.dicts("Z_incl", sectors, cat=LpBinary)
    
    # M Grande (Upper Bound) - M = M0 = 1 é suficiente, pois a soma dos pesos não pode exceder 1.
    M_val = M0 
    
    for sector_id in sectors:
        assets_in_sector = [j for j in assets if sector_map[j] == sector_id]
        sum_x_sector = lpSum(x[j] for j in assets_in_sector)
        
        # Se o setor for incluído (Z_incl[sector_id]=1), a soma dos pesos deve ser >= min_sector_weight_f
        # -sum_x_sector + min_sector_weight_f * Z_incl[sector_id] <= 0
        prob += -sum_x_sector + M_val * Z_incl[sector_id] >= 0, f"Sector_Lower_Bound_1_{sector_id}" # sum_x_sector >= min_sector_weight_f * Z_incl[sector_id] é a intenção
        
        # Se o setor for excluído (Z_incl[sector_id]=0), a soma dos pesos deve ser 0
        prob += sum_x_sector <= M_val * Z_incl[sector_id], f"Sector_Lower_Bound_2_{sector_id}"
        
        # Restrição de peso mínimo (f) para o setor, se for incluído.
        # sum_k(x_k) + M * (1 - Z_incl) >= f
        prob += sum_x_sector + M_val * (1 - Z_incl[sector_id]) >= min_sector_weight_f, f"Sector_Lower_Bound_3_{sector_id}"

        
    # 5b. Restrição de Contagem Mínima de Setores
    # sum_j ( Z_j_incl ) >= min_num_sectors_a
    prob += lpSum(Z_incl[s] for s in sectors) >= min_num_sectors_a, "Min_Sectors_Constraint"

    
    # --- Resolução do Problema ---
    prob.solve()
    
    # --- Resultados ---
    if LpStatus[prob.status] == "Optimal":
        total_risk = value(prob.objective)
        
        portfolio = {
            f"Asset_{j}": value(x[j]) for j in assets if value(x[j]) > 1e-6
        }
        
        total_return = sum(r_j[j] * value(x[j]) for j in assets)
        
        active_sectors = {
            s: value(Z_incl[s]) for s in sectors if value(Z_incl[s]) > 0.5 
        }
        
        return {
            "Status": LpStatus[prob.status],
            "Risk_MAD": total_risk,
            "Portfolio_Return": total_return,
            "Portfolio_Weights": portfolio,
            "Active_Sectors": active_sectors
        }
    else:
        return {"Status": LpStatus[prob.status], "Risk_MAD": np.nan}


# --- 3. Execução e Interface do Console ---

def run_optimization_tool():
    """Executa o algoritmo de otimização de portfólio com dados simulados."""
    
    print("--- Otimização de Portfólio MAD (Chang Modificado) ---")
    print("Escolha o tamanho do dataset simulado:")
    print("Pequeno (10 ativos, 5 setores, 12 meses)")
    print("Médio (30 ativos, 10 setores, 36 meses - Simula BIST-30)")
    
    choice = input("Digite pequeno ou medio: ")
    
    # Parâmetros com base no artigo e na escolha do usuário
    if choice == 'pequeno':
        # Dataset Pequeno
        num_assets = 10
        num_periods = 12
        num_sectors = 5
        min_sector_weight_f = 0.05
        min_num_sectors_a = 3
        print(f"\nUsando dataset Pequeno ({num_assets} ativos, {num_periods} meses, {num_sectors} setores).")
    elif choice == 'medio':
        # Dataset Médio (Simula o BIST-30)
        num_assets = 30
        num_periods = 36
        num_sectors = 10
        min_sector_weight_f = 0.05
        min_num_sectors_a = 5
        print(f"\nUsando dataset Médio ({num_assets} ativos, {num_periods} meses, {num_sectors} setores).")
    else:
        print("Escolha inválida. Saindo.")
        return

    # Geração de Dados
    (r_jt, r_j, a_jt, lambda_j, lambda_ort, rho_M0, sector_map) = \
        generate_simulated_data(num_assets, num_periods, num_sectors, target_return_multiplier=1.0)
        
    print(f"Retorno Alvo ($\rho M_0$): {rho_M0:.4f}")
    print(rf"Volume Médio do Índice ($\lambda_{{ort}}$): {lambda_ort:.2f}")

    # Execução da Otimização
    results = mad_portfolio_optimization(r_j, a_jt, lambda_j, lambda_ort, rho_M0, sector_map,
                                         min_sector_weight_f, min_num_sectors_a)

    print("\n" + "="*50)
    print(f"## Resultados da Otimização ({results['Status']})")
    print("="*50)

    if results["Status"] == "Optimal":
        print(f"Risco Mínimo (Valor da F. Objetivo): {results['Risk_MAD']:.4f}")
        print(f"Retorno do Portfólio (Mensal): {results['Portfolio_Return']:.4f} (Alvo: {rho_M0:.4f})")
        print(f"Número de Setores Ativos: {len(results['Active_Sectors'])} (Mínimo requerido: {min_num_sectors_a})")
        
        print("\n### Distribuição do Portfólio (Pesos)")
        portfolio_df = pd.DataFrame([
            (asset, f"Setor {sector_map[int(asset.split('_')[1])]}", weight * 100) 
            for asset, weight in results["Portfolio_Weights"].items()
        ], columns=["Ativo", "Setor", "Peso (%)"])
        
        print(portfolio_df.to_string(index=False))

        print("\n### Setores Incluídos (Z_incl = 1)")
        active_sectors_df = pd.DataFrame([
            (f"Setor {s}", "Sim") 
            for s in results["Active_Sectors"].keys()
        ], columns=["Setor", "Incluído"])
        
        print(active_sectors_df.to_string(index=False))
        
    else:
        print("Não foi encontrada uma solução ótima. O problema pode ser inviável.")

run_optimization_tool()