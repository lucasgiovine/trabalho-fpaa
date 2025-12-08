# Pseudocódigo: XGBoost-MOGA
### Hybrid Gene Selection Approach using XGBoost and Multi-Objective Genetic Algorithm

Este algoritmo descreve a abordagem híbrida proposta para seleção de genes em classificação de câncer, combinando **XGBoost** (estágio de filtragem) com um **Algoritmo Genético Multi-Objetivo (MOGA)** (estágio de otimização).

---

## Estrutura do Algoritmo

**Entradas:**
*   $D$: Dataset de expressão gênica (Amostras $X$, Classes $Y$)
*   $P_{XGB}$: Parâmetros do XGBoost (n_estimators=100, max_depth=3, learning_rate=0.3)
*   $P_{MOGA}$: Parâmetros do GA (População=100, Gerações=50, Crossover=0.8, Mutação=0.01)

**Saída:**
*   $S_{best}$: O subconjunto ótimo de genes selecionados

---

### Procedimento

```python
ALGORITHM XGBoost_MOGA(D, P_XGB, P_MOGA):

    # ---------------------------------------------------------
    # ESTÁGIO 1: Filtragem de Características (Embedded Method)
    # ---------------------------------------------------------
    
    # 1. Treinar o modelo XGBoost inicial
    modelo_xgb = XGBoost.train(D, params=P_XGB)
    
    # 2. Extrair importância das características (Gain/Weight)
    importancias = modelo_xgb.feature_importances_
    
    # 3. Filtrar genes irrelevantes
    # Seleciona apenas genes onde a importância > 0
    F_inicial = [gene for gene in D.features if importancias[gene] > 0]
    
    # Atualizar o dataset para conter apenas as colunas em F_inicial
    D_reduzido = D.subset(features=F_inicial)

    # ---------------------------------------------------------
    # ESTÁGIO 2: Otimização Genética (Wrapper Method)
    # ---------------------------------------------------------
    
    # 4. Inicialização da População
    # Cada indivíduo é um vetor binário representando a presença/ausência de genes em F_inicial
    Populacao = Initialize_Population(size=P_MOGA.population, num_genes=len(F_inicial))
    
    geracao = 0
    
    WHILE geracao < P_MOGA.generations:
    
        # A. Avaliação de Aptidão (Fitness)
        fitness_scores = []
        FOR individuo IN Populacao:
            # Decodificar o indivíduo para obter subconjunto de genes ativos
            genes_ativos = Decode(individuo)
            
            # Avaliar usando classificador KNN (K=5) com validação cruzada
            modelo_knn = KNN(n_neighbors=5)
            acuracia = CrossValidate(modelo_knn, D_reduzido[genes_ativos])
            
            fitness_scores.append(acuracia)
        
        # B. Seleção (Tournament Selection)
        # Seleciona os melhores pais competindo aleatoriamente
        Pais = Tournament_Selection(Populacao, fitness_scores)
        
        # C. Crossover (Uniform Crossover)
        # Probabilidade = 0.8
        Filhos = []
        FOR i IN range(0, len(Pais), 2):
            filho1, filho2 = Uniform_Crossover(Pais[i], Pais[i+1], prob=0.8)
            Filhos.append(filho1, filho2)
            
        # D. Mutação (Simple Mutation)
        # Probabilidade = 0.01 (inverte bits aleatórios)
        FOR filho IN Filhos:
            Mutate(filho, prob=0.01)
            
        # Atualizar População
        Populacao = Filhos
        geracao = geracao + 1

    # ---------------------------------------------------------
    # FINALIZAÇÃO
    # ---------------------------------------------------------
    
    # Selecionar o melhor indivíduo da última geração
    Melhor_Individuo = Find_Max_Fitness(Populacao)
    S_best = Decode(Melhor_Individuo)
    
    RETURN S_best
