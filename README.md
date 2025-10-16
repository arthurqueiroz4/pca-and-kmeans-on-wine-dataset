## 1. Carregamento e Padronização

Os dados são carregados e padronizados para que todas as variáveis tenham o mesmo peso:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

## 2. Redução de Dimensionalidade (PCA)

O PCA reduz as 13 variáveis originais para 2 componentes principais, mantendo 55,41% da variância:

```python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

## 3. Agrupamento (K-Means)
O K-Means é um algoritmo de agrupamento (clustering) que divide um conjunto de dados em K grupos com base na semelhança entre os pontos.
Aplicamos K-Means para identificar 3 clusters, correspondendo às classes de vinho:

```python
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X_pca)
```

## 4. Visualização

São gerados dois gráficos:

Clusters encontrados pelo K-Means

Classes reais dos vinhos

```python
sns.scatterplot(x='Componente Principal 1', y='Componente Principal 2', hue='Cluster_KMeans', data=pca_df)
```

📊 Resultado

Mesmo sem conhecer as classes verdadeiras, o K-Means consegue formar grupos semelhantes às categorias reais de vinhos, mostrando a eficiência do PCA combinado com K-Means.
