# Modelo de Otimização de Portfólio (MAD Estendido)

**Referência:** *Developing a Portfolio Optimization Model Based on Linear Programming under Certain Constraints* (Erdaş, M. L.) [2]

Este algoritmo descreve a modelagem matemática para um *solver* de Programação Linear Inteira Mista (MILP). Ele estende o modelo clássico de Desvio Médio Absoluto (MAD) de Chang (2005) adicionando duas inovações principais: **restrições de diversificação setorial** (para mitigar risco não-sistemático) e **restrições de volume de negociação** (para garantir liquidez).

## Pseudocódigo / Modelagem

```python
ALGORITHM Portfolio_Optimization_Extended(H, P_risk, P_div, P_liq):
    """
    Entradas:
      H       : Matriz de histórico de retornos (T períodos x N ações)
      P_risk  : Parâmetro de retorno mínimo esperado (rho)
      P_div   : Parâmetros de diversificação (ex: min_setores = 5)
      P_liq   : Volume médio de negociação do mercado (V_mkt)

    Saída:
      X_opt   : Vetor de pesos ótimos para o portfólio
    """

    # ---------------------------------------------------------
    # 1. VARIÁVEIS DE DECISÃO
    # ---------------------------------------------------------
    
    # x[j]: Peso da ação j no portfólio (0 a 1)
    x = Variable(size=N, type=Continuous, lower=0, upper=1)
    
    # d[t]: Desvio absoluto no tempo t (auxiliar para risco L1)
    d = Variable(size=T, type=Continuous, lower=0)
    
    # z[k]: Variável binária: 1 se o Setor k for escolhido, 0 caso contrário
    z = Variable(size=Num_Setores, type=Binary)

    # ---------------------------------------------------------
    # 2. FUNÇÃO OBJETIVO (Minimizar Risco)
    # ---------------------------------------------------------
    
    # Minimizar o Desvio Médio Absoluto (Mean Absolute Deviation - MAD)
    # Equivalente a minimizar a variância, mas linear
    Objective = Minimize( (1/T) * Sum(d[t] for t in range(T)) )

    # ---------------------------------------------------------
    # 3. RESTRIÇÕES (CONSTRAINTS)
    # ---------------------------------------------------------
    
    Constraints = []
    
    # --- A. Risco e Retorno (Modelo Base MAD) ---
    
    # Linearização do risco: d[t] captura desvios negativos da média
    Medias = Mean(H, axis=0) 
    FOR t IN range(T):
        Constraints.append( d[t] + Sum((H[t][j] - Medias[j]) * x[j]) >= 0 )

    # Retorno esperado do portfólio >= Retorno Mínimo (rho)
    Constraints.append( Sum(Medias[j] * x[j]) >= P_risk.rho )
    
    # Orçamento: Soma dos pesos = 100%
    Constraints.append( Sum(x) == 1.0 )

    # --- B. Diversificação Setorial (Inovação 1) ---
    
    FOR k IN range(Num_Setores):
        Acoes_Setor_K = Get_Indices(Setor[k])
        
        # Lógica Binária: Se z[k]=0, nenhuma ação do setor k pode ser comprada
        Constraints.append( Sum(x[j] for j in Acoes_Setor_K) <= z[k] )
        
        # Limite Mínimo Prático: Se z[k]=1, investe-se pelo menos 5% no setor
        Constraints.append( Sum(x[j] for j in Acoes_Setor_K) >= 0.05 * z[k] )

    # Garante a presença de um número mínimo de setores (ex: 5)
    Constraints.append( Sum(z) >= P_div.min_setores )

    # --- C. Volume de Negociação (Inovação 2) ---
    
    # A liquidez média ponderada do portfólio deve superar a média do mercado
    Vol_Medio_Acoes = Mean_Volume(H) 
    Constraints.append( Sum(Vol_Medio_Acoes[j] * x[j]) >= P_liq.V_mkt )

    # ---------------------------------------------------------
    # 4. SOLUÇÃO
    # ---------------------------------------------------------
    
    # Resolver usando Solver Linear (ex: Gurobi, CPLEX, GLPK)
    Solution = Solve_Linear_Program(Objective, Constraints)
    
    X_opt = Solution.values(x)
    RETURN X_opt
