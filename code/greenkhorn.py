import numpy as np

# --- 1. Funções Auxiliares e de Setup ---

def compute_cost_matrix_1d(n):
    """Cria uma matriz de custo para uma grade 1D: C(i, j) = |i - j|."""
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = abs(i - j)
    # Normalização
    return C / C.max()

def define_problem(size):
    """Define as entradas do problema (n, r, c, C) com base no tamanho."""
    if size == 'pequeno':
        n = 5
        # Oferta nas posições 0 e 1, Demanda nas posições 3 e 4
        r = np.array([0.5, 0.5, 0.0, 0.0, 0.0]) 
        c = np.array([0.0, 0.0, 0.0, 0.5, 0.5])
        epsilon = 0.1
    elif size == 'medio':
        n = 10
        # Oferta concentrada no início
        r = np.zeros(n)
        r[:4] = 0.25
        # Demanda concentrada no fim
        c = np.zeros(n)
        c[6:] = 0.25
        epsilon = 0.05
    else:
        raise ValueError("Tamanho inválido. Escolha 'pequeno' ou 'medio'.")
        
    C = compute_cost_matrix_1d(n)
    return n, r, c, C, epsilon

# --- 2. Algoritmo GREENKHORN (Greedy Sinkhorn) ---

def greenkhorn(A, r, c, epsilon_prime, max_iter=2000):
    """
    Implementação Heurística do GREENKHORN (Greedy Sinkhorn)
    Atualiza o marginal (linha ou coluna) que está mais longe do alvo.
    """
    n = A.shape[0]
    
    # 1. Inicializa o plano de transporte P_k (A normalizado)
    P_k = A / np.sum(A)
    # Inicializa os fatores de escala
    u = np.ones(n) # Corresponde a exp(x)
    v = np.ones(n) # Corresponde a exp(y)

    k = 0
    
    def dist_poly(Mat, r_target, c_target):
        r_mat = np.sum(Mat, axis=1)
        c_mat = np.sum(Mat, axis=0)
        return np.sum(np.abs(r_mat - r_target)) + np.sum(np.abs(c_mat - c_target))
        
    # Itera até convergir ou atingir o máximo de iterações
    while dist_poly(P_k, r, c) > epsilon_prime and k < max_iter:
        k += 1
        
        # 1. Calcular as somas marginais atuais
        r_Pk = np.sum(P_k, axis=1)
        c_Pk = np.sum(P_k, axis=0)
        
        # 2. Calcular o desvio em relação ao alvo (medida de ganância)
        r_desvio = np.abs(r_Pk - r)
        c_desvio = np.abs(c_Pk - c)
        
        # 3. Determinar o maior desvio (a coordenada mais "desequilibrada")
        max_r_desvio = np.max(r_desvio)
        max_c_desvio = np.max(c_desvio)
        
        if max_r_desvio >= max_c_desvio:
            # 4a. Atualizar uma Linha (r): Encontrar o índice 'i' com o desvio máximo
            i = np.argmax(r_desvio)
            
            # Novo fator de escala u_i
            # u_i(novo) = u_i(antigo) * r_i(alvo) / r_i(atual)
            u[i] = u[i] * (r[i] / r_Pk[i])
            
            # Recalcular a linha i de P_k: P_k[i, j] = u_i * A[i, j] * v_j
            P_k[i, :] = u[i] * A[i, :] * v
            
        else:
            # 4b. Atualizar uma Coluna (c): Encontrar o índice 'j' com o desvio máximo
            j = np.argmax(c_desvio)
            
            # Novo fator de escala v_j
            # v_j(novo) = v_j(antigo) * c_j(alvo) / c_j(atual)
            v[j] = v[j] * (c[j] / c_Pk[j])
            
            # Recalcular a coluna j de P_k: P_k[i, j] = u_i * A[i, j] * v_j
            P_k[:, j] = u * A[:, j] * v[j]
            
    # Reconstrução final (apenas por segurança, mas P_k já deveria estar atualizado)
    # P_k = np.diag(u) @ A @ np.diag(v) 
    
    return P_k


# --- 3. Algoritmo ROUND (Arredondamento) ---

def round_transpoly(F, r, c):
    """
    Algoritmo 2: ROUND
    Arredonda a matriz F para garantir que seja uma solução viável exata.
    (Mesma função do código anterior)
    """
    n = F.shape[0]
    
    # 1. Ajuste das linhas
    r_F = np.sum(F, axis=1)
    r_ratio = np.divide(r, r_F, out=np.ones_like(r), where=r_F!=0)
    x_vals = np.minimum(r_ratio, 1)
    X = np.diag(x_vals)
    
    F_prime = X @ F
    
    # 2. Ajuste das colunas
    c_F_prime = np.sum(F_prime, axis=0)
    c_ratio = np.divide(c, c_F_prime, out=np.ones_like(c), where=c_F_prime!=0)
    y_vals = np.minimum(c_ratio, 1)
    Y = np.diag(y_vals)
    
    F_double_prime = F_prime @ Y
    
    # 3. Correção de erro residual
    err_r = r - np.sum(F_double_prime, axis=1)
    err_c = c - np.sum(F_double_prime, axis=0)
    
    err_r_norm = np.sum(np.abs(err_r))
    if err_r_norm == 0:
        return F_double_prime
        
    G = F_double_prime + np.outer(err_r, err_c) / err_r_norm
    
    return G

# --- 4. Algoritmo Principal APPROXOT (Utilizando GREENKHORN) ---

def approx_ot(C, r, c, epsilon):
    """
    Algoritmo 1: APPROXOT, utilizando GREENKHORN para a projeção.
    """
    n = C.shape[0]
    
    C_norm = np.max(np.abs(C))
    if C_norm == 0: C_norm = 1
    
    # Parâmetros teóricos (pode ser ajustado para otimização prática)
    eta = 4 * np.log(n) / epsilon
    epsilon_prime = epsilon / (8 * C_norm)
    
    print(f"\n--- Parâmetros Calculados ---")
    print(f"Dimensão (N): {n}x{n}")
    print(f"Fator de Regularização (eta): {eta:.2f}")
    print(f"Tolerância do GREENKHORN (epsilon'): {epsilon_prime:.5f}")

    # Passo 1: A = exp(-eta C)
    A = np.exp(-eta * C)
    
    # Passo 2: B = PROJ(A) -> Usando GREENKHORN (a variação proposta)
    B = greenkhorn(A, r, c, epsilon_prime)
    
    # Passo 3: P_hat = ROUND(B)
    P_hat = round_transpoly(B, r, c)
    
    return P_hat

# --- Execução Principal com Escolha do Usuário ---

while True:
    tamanho = input("Qual dataset você deseja rodar? Digite 'pequeno' (5x5) ou 'medio' (10x10): ").lower().strip()
    if tamanho in ['pequeno', 'medio']:
        break
    print("Opção inválida. Por favor, digite 'pequeno' ou 'medio'.")

try:
    # 1. Definir o problema
    n, r, c, C, epsilon = define_problem(tamanho)

    print("\n=============================================")
    print(f"Iniciando Transporte Ótimo para Dataset {tamanho.upper()}")
    print("=============================================")
    print(f"Oferta (r): {r}")
    print(f"Demanda (c): {c}")

    # 2. Rodar o algoritmo
    P_final = approx_ot(C, r, c, epsilon)

    # 3. Exibir Resultados
    print("\n--- Resultados Finais ---")
    print("Matriz de Transporte Calculada (P_hat):")
    # Exibe a matriz arredondada para 3 casas decimais
    print(np.round(P_final, 3))
    print("\nVerificação das Somas Marginais (Oferta):", np.sum(P_final, axis=1))
    print("Verificação das Somas Marginais (Demanda):", np.sum(P_final, axis=0))
    print(f"Custo Total Aproximado (P_hat * C): {np.sum(P_final * C):.4f}")

except ValueError as e:
    print(f"Erro: {e}")
except Exception as e:
    print(f"Ocorreu um erro inesperado: {e}")