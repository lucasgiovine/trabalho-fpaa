import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import random
import sys

# ==============================================================================
# CONFIGURAÇÃO DOS PARÂMETROS (Baseado nas Tabelas 1 e 2 do PDF)
# ==============================================================================
# Tabela 1: Parâmetros do XGBoost [cite: 225]
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 3,
    'subsample': 0.75,
    'learning_rate': 0.3,
    'use_label_encoder': False,
    'eval_metric': 'logloss'
}

# Tabela 2: Parâmetros do MOGA (Algoritmo Genético) [cite: 227]
MOGA_PARAMS = {
    'population_size': 100,      # "population": 100
    'generations': 50,           # "iteration": 50
    'crossover_prob': 0.8,       # "crossover probability": 0.8
    'mutation_prob': 0.01,       # "mutation probability": 0.01
    'k_neighbors': 5             # "fitness": K-nearest neighbor K=5
}

# ==============================================================================
# FUNÇÕES AUXILIARES
# ==============================================================================

def gerar_dataset(tipo):
    """
    Gera um dataset simulado de microarray (genes vs amostras).
    Microarrays geralmente têm muitas features e poucas amostras.
    """
    if tipo == '1': # Pequeno
        print("\n--- Gerando Dataset PEQUENO ---")
        X, y = make_classification(n_samples=150, n_features=200, n_informative=20, 
                                   n_redundant=10, random_state=42)
    elif tipo == '2': # Médio
        print("\n--- Gerando Dataset MÉDIO ---")
        X, y = make_classification(n_samples=300, n_features=1000, n_informative=50, 
                                   n_redundant=20, random_state=42)
    else:
        print("Opção inválida.")
        sys.exit()
    
    # Nomes genéricos para os genes (ex: Gene_0, Gene_1...)
    feature_names = [f"Gene_{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=feature_names), pd.Series(y)

# ==============================================================================
# CLASSE DO ALGORITMO GENÉTICO (MOGA - Stage 2)
# ==============================================================================
class GeneticSelector:
    def __init__(self, X_train, X_test, y_train, y_test, original_features):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train.values
        self.y_test = y_test.values
        self.features = original_features
        self.n_features = len(original_features)
        self.pop_size = MOGA_PARAMS['population_size']
        self.generations = MOGA_PARAMS['generations']
        self.cx_prob = MOGA_PARAMS['crossover_prob']
        self.mut_prob = MOGA_PARAMS['mutation_prob']
        self.knn = KNeighborsClassifier(n_neighbors=MOGA_PARAMS['k_neighbors'])

    def init_population(self):
        # Inicializa população aleatória de vetores binários (0 ou 1) [cite: 142, 203]
        return [np.random.randint(0, 2, self.n_features) for _ in range(self.pop_size)]

    def fitness(self, individual):
        # Decodifica o indivíduo: Seleciona colunas onde o gene é 1
        cols_idx = [i for i, gene in enumerate(individual) if gene == 1]
        
        # Se nenhuma feature for selecionada, fitness é 0
        if len(cols_idx) == 0:
            return 0.0
        
        # Filtra os dados de treino e teste
        X_tr_subset = self.X_train.iloc[:, cols_idx]
        X_te_subset = self.X_test.iloc[:, cols_idx]
        
        # Calcula acurácia usando KNN (Eq. 8 do PDF) 
        self.knn.fit(X_tr_subset, self.y_train)
        predictions = self.knn.predict(X_te_subset)
        return accuracy_score(self.y_test, predictions)

    def selection(self, population, fitnesses):
        # Seleção por Torneio (Tournament Selection) [cite: 159, 160]
        selected = []
        for _ in range(self.pop_size):
            # Seleciona aleatoriamente indivíduos para o torneio
            contestants = random.sample(list(zip(population, fitnesses)), 3)
            # O melhor vence
            winner = max(contestants, key=lambda x: x[1])[0]
            selected.append(winner)
        return selected

    def crossover(self, parent1, parent2):
        # Uniform Crossover [cite: 178]
        if random.random() < self.cx_prob:
            mask = np.random.randint(0, 2, self.n_features)
            child1 = np.where(mask, parent1, parent2)
            child2 = np.where(mask, parent2, parent1)
            return child1, child2
        return parent1.copy(), parent2.copy()

    def mutation(self, individual):
        # Simple Mutation (Bit Flip) [cite: 183, 185]
        for i in range(self.n_features):
            if random.random() < self.mut_prob:
                individual[i] = 1 - individual[i] # Inverte 0 para 1 ou 1 para 0
        return individual

    def run(self):
        print(f"   -> Iniciando GA com {self.n_features} features pré-selecionadas...")
        population = self.init_population()
        best_global_fitness = 0.0
        best_global_ind = None

        for gen in range(self.generations):
            fitnesses = [self.fitness(ind) for ind in population]
            
            # Monitoramento do melhor da geração
            max_fit = max(fitnesses)
            if max_fit > best_global_fitness:
                best_global_fitness = max_fit
                best_idx = fitnesses.index(max_fit)
                best_global_ind = population[best_idx].copy()
            
            # Print de progresso a cada 10 gerações
            if (gen + 1) % 10 == 0:
                print(f"      Geração {gen+1}/{self.generations} - Melhor Acurácia (KNN): {best_global_fitness:.4f}")

            # Seleção
            parents = self.selection(population, fitnesses)
            
            # Crossover e Mutação para criar nova geração
            next_pop = []
            for i in range(0, self.pop_size, 2):
                p1, p2 = parents[i], parents[i+1]
                c1, c2 = self.crossover(p1, p2)
                next_pop.append(self.mutation(c1))
                next_pop.append(self.mutation(c2))
            
            population = next_pop

        # Retorna as features selecionadas pelo melhor indivíduo
        selected_mask = best_global_ind == 1
        selected_features = [self.features[i] for i, val in enumerate(selected_mask) if val]
        return selected_features, best_global_fitness

# ==============================================================================
# PIPELINE PRINCIPAL (XGBoost-MOGA)
# ==============================================================================
def main():
    print("=== Algoritmo XGBoost-MOGA ===")
    print("Selecione o tamanho do dataset simulado:")
    print("1 - Pequeno (150 amostras, 200 features)")
    print("2 - Médio   (300 amostras, 1000 features)")
    escolha = input("Digite sua escolha (1 ou 2): ").strip()

    # 1. Carregar Dataset
    X, y = gerar_dataset(escolha)
    
    # Dividir em Treino/Teste para validação final
    # O artigo menciona 10-fold CV no final, mas aqui faremos hold-out simples para demonstração
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    print(f"\n[INFO] Dataset Original: {X.shape[1]} features.")

    # -------------------------------------------------------------------------
    # ESTÁGIO 1: XGBoost (Embedded Method)
    # -------------------------------------------------------------------------
    print("\n--- Estágio 1: Seleção via XGBoost ---")
    xgb_model = xgb.XGBClassifier(**XGB_PARAMS)
    xgb_model.fit(X_train, y_train)

    # Selecionar features com importância > 0 
    importances = xgb_model.feature_importances_
    indices_selected = np.where(importances > 0)[0]
    genes_fase1 = X.columns[indices_selected].tolist()
    
    print(f"[RESULTADO FASE 1] Features mantidas: {len(genes_fase1)} de {X.shape[1]}")
    
    if len(genes_fase1) == 0:
        print("Erro: Nenhuma feature selecionada pelo XGBoost.")
        return

    # Reduzir dataset para as features da Fase 1
    X_train_reduced = X_train[genes_fase1]
    X_test_reduced = X_test[genes_fase1]

    # -------------------------------------------------------------------------
    # ESTÁGIO 2: MOGA (Wrapper Method)
    # -------------------------------------------------------------------------
    print("\n--- Estágio 2: Otimização via Algoritmo Genético (MOGA) ---")
    # Nota: No artigo, MOGA usa KNN como fitness [cite: 151, 152]
    
    ga = GeneticSelector(X_train_reduced, X_test_reduced, y_train, y_test, genes_fase1)
    best_features, best_acc = ga.run()

    print("\n=============================================")
    print("       RESULTADOS FINAIS (XGBoost-MOGA)      ")
    print("=============================================")
    print(f"Total de Genes Originais: {X.shape[1]}")
    print(f"Genes após XGBoost:       {len(genes_fase1)}")
    print(f"Genes Finais (MOGA):      {len(best_features)}")
    print(f"Acurácia Final (KNN):     {best_acc:.4f}")
    print("\nLista de Genes Selecionados:")
    print(best_features)

if __name__ == "__main__":
    main()