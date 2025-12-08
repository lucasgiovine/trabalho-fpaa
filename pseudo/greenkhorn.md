# Algoritmo Greenkhorn (Greedy Sinkhorn)

**Referência:** *Near-linear time approximation algorithms for optimal transport via Sinkhorn iteration* (Altschuler et al.) [1]

O **Greenkhorn** é uma variante do algoritmo de Sinkhorn para resolver o problema de Transporte Ótimo Entrópico. Diferente do método clássico que atualiza todas as linhas e colunas alternadamente, o Greenkhorn utiliza uma estratégia "gulosa" (greedy), atualizando apenas a linha ou coluna que apresenta o maior erro na iteração atual. Isso resulta em uma convergência computacionalmente mais eficiente na prática.

## Pseudocódigo

```python
ALGORITHM Greenkhorn(C, r, c, epsilon):
    """
    Entradas:
      C       : Matriz de Custos (n x n)
      r       : Vetor de probabilidade alvo para as linhas (soma = 1)
      c       : Vetor de probabilidade alvo para as colunas (soma = 1)
      epsilon : Tolerância de erro desejada (precisão)

    Saída:
      P       : Matriz de transporte (acoplamento) aproximada
    """

    # ---------------------------------------------------------
    # 1. INICIALIZAÇÃO
    # ---------------------------------------------------------
    
    n = len(r)
    
    # Define o parâmetro de regularização eta (baseado na teoria)
    eta = 4 * log(n) / epsilon
    
    # Calcula a matriz kernel inicial K = exp(-eta * C)
    A = exp(-eta * C)
    
    # Normaliza A para que a soma total dos elementos seja 1
    A = A / sum(A)
    
    # Inicializa vetores de escalonamento (potenciais duais)
    x = zeros(n)
    y = zeros(n)
    
    # Calcula somas marginais atuais da matriz A
    r_A = sum(A, axis=1) # Somas das linhas
    c_A = sum(A, axis=0) # Somas das colunas

    # Define a função de ganho rho baseada na Divergência KL
    # rho(target, current) = current - target + target * log(target / current)
    def rho(a, b):
        return b - a + a * log(a / b)

    # ---------------------------------------------------------
    # 2. LOOP GULOSO (GREEDY ITERATIONS)
    # ---------------------------------------------------------
    
    # O loop continua até que a distância L1 das marginais seja aceitável
    # dist_L1 = soma(|vetor_alvo - vetor_atual|)
    WHILE (dist_L1(r, r_A) + dist_L1(c, c_A)) > epsilon:
    
        # A. Encontrar o melhor candidato para atualização
        # Calcula o ganho potencial (erro) para todas as linhas e colunas
        Ganhos_Linhas  = [rho(r[i], r_A[i]) for i in range(n)]
        Ganhos_Colunas = [rho(c[j], c_A[j]) for j in range(n)]
        
        # Identifica os índices com o erro máximo
        i_best = argmax(Ganhos_Linhas)
        j_best = argmax(Ganhos_Colunas)
        
        # B. Atualização Gulosa (Escolhe Linha OU Coluna)
        IF Ganhos_Linhas[i_best] > Ganhos_Colunas[j_best]:
            # --- Atualizar LINHA i_best ---
            # Calcula fator de correção para a linha escolhida
            fator_correcao = r[i_best] / r_A[i_best]
            
            # Atualiza a matriz A (apenas a linha muda)
            A[i_best, :] = A[i_best, :] * fator_correcao
            
            # Atualiza somas marginais afetadas
            r_A[i_best] = r[i_best]        # A linha fica perfeita
            c_A = sum(A, axis=0)           # As colunas mudam ligeiramente
            
        ELSE:
            # --- Atualizar COLUNA j_best ---
            # Calcula fator de correção para a coluna escolhida
            fator_correcao = c[j_best] / c_A[j_best]
            
            # Atualiza a matriz A (apenas a coluna muda)
            A[:, j_best] = A[:, j_best] * fator_correcao
            
            # Atualiza somas marginais afetadas
            c_A[j_best] = c[j_best]        # A coluna fica perfeita
            r_A = sum(A, axis=1)           # As linhas mudam ligeiramente

    # ---------------------------------------------------------
    # 3. FINALIZAÇÃO
    # ---------------------------------------------------------
    
    P = A
    RETURN P
