# Activité pratique n° 1 · Mise en œuvre de PyTorch

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale · EMSI**

Ce dépôt reprend la démonstration du cours sur les bases de PyTorch, puis résout les quatre exercices de fin de notebook : une régression, une classification sur Iris, un MLP et un CNN sur MNIST.

| Exercice | Modèle | Résultat sur le jeu de test |
|---|---|---|
| 1. Prédiction du salaire | Régression linéaire | Erreur moyenne (MAE) de 382 DH |
| 2. Fleurs Iris | MLP 4 → 16 → 3 | 100 % (30 fleurs) |
| 3. Chiffres MNIST | MLP 784 → 128 → 10 | 97,58 % |
| 4. Chiffres MNIST | CNN à 2 convolutions | 98,88 % |

Ces valeurs viennent des sorties enregistrées dans [Activité pratique Bases de Pytorch.ipynb](./Activite%CC%81%20pratique%20Bases%20de%20Pytorch.ipynb), exécuté sur CPU avec PyTorch 2.14.1. Un nouvel entraînement peut donner des valeurs légèrement différentes.

## Partie 1 : les bases

Le notebook parcourt les tenseurs, `autograd`, `nn.Module`, les fonctions d'activation, les fonctions de perte, les optimiseurs, le Dropout et le `DataLoader`. Deux exemples complets terminent cette partie :

- **Régression** sur des données générées par `y = 3x + 2` avec du bruit : le modèle retrouve `w = 2,99` et `b = 2,03` (R² = 0,972).
- **Classification binaire** de deux nuages de points : 100 % d'exactitude, mesurée sur les données d'entraînement.

Tous les entraînements suivent la même boucle :

```python
optimizer.zero_grad()              # remettre les gradients à zéro
loss = criterion(model(X), y)      # prédire et mesurer l'erreur
loss.backward()                    # calculer les gradients
optimizer.step()                   # mettre à jour les poids
```

## Exercice 1 : prédire un salaire

**Données.** 300 salariés simulés avec `salaire = 4000 + 600 × ancienneté + 1500 × expertise + bruit`, où le bruit a un écart-type de 500 DH. 80 % servent à l'entraînement et 20 % au test.

![Salaire selon l'ancienneté et l'expertise](docs/figures/ex1-salaires.png)

**Modèle.** `nn.Linear(2, 1)`, perte MSE, optimiseur SGD, 500 époques. Les entrées sont normalisées avec la moyenne et l'écart-type du jeu d'entraînement.

![Perte d'entraînement de la régression](docs/figures/ex1-perte.png)

| Mesure | Obtenu | Valeur de génération |
|---|---|---|
| Effet d'une année d'ancienneté | 592,66 DH | 600 DH |
| Effet d'un niveau d'expertise | 1 490,75 DH | 1 500 DH |
| Salaire de base | 4 090,30 DH | 4 000 DH |
| Salaire pour 7 ans et une expertise de 4 | 14 201,94 DH | 14 200 DH |

**Interprétation.** La MAE de 382 DH est proche de l'erreur minimale possible : avec un bruit gaussien d'écart-type 500, l'écart absolu moyen vaut environ 400 DH. Le modèle a donc appris la relation, et l'erreur restante vient du bruit.

## Exercice 2 : classer les fleurs Iris

**Modèle.** `Linear(4, 16)`, ReLU, `Linear(16, 3)`, perte `CrossEntropyLoss`, optimiseur Adam, 200 époques. 120 fleurs servent à l'entraînement et 30 au test, avec la même proportion de chaque espèce.

![Perte d'entraînement sur Iris](docs/figures/ex2-perte-iris.png)

| Modèle | Exactitude (test) |
|---|---|
| Avec une couche cachée de 16 neurones | 100 % |
| Sans couche cachée, `Linear(4, 3)` | 90 % |

La fleur `[5.1, 3.5, 1.4, 0.2]` est classée *setosa*.

**Interprétation.** La couche cachée permet une frontière non linéaire entre les espèces. Avec 30 fleurs de test, une seule erreur ferait baisser le score de 3,3 points : le 100 % ne garantit pas un modèle parfait.

## Exercice 3 : MLP sur MNIST

**Modèle.** `Flatten`, `Linear(784, 128)`, ReLU, `Linear(128, 10)`, optimiseur Adam, 5 époques, lots de 64 images.

| Époque | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Perte | 0,3542 | 0,1669 | 0,1166 | 0,0888 | 0,0698 |

Exactitude, précision, rappel et F1 (moyennes pondérées) valent tous 97,58 % sur les 10 000 images de test. La confusion la plus fréquente est un 4 pris pour un 9 ou l'inverse (22 cas).

![Exemples mal classés par le MLP](docs/figures/ex3-erreurs-mlp.png)

Les poids sont enregistrés dans `mnist_mlp.pth`, puis rechargés dans un nouveau réseau sans réentraînement.

## Exercice 4 : CNN sur MNIST

**Modèle.** Deux blocs `Conv2d`, ReLU et `MaxPool2d` (16 puis 32 filtres), suivis de `Linear(1568, 128)` et `Linear(128, 10)`. Chaque pooling divise la taille de l'image par deux, de 28 à 14 puis 7, d'où `32 × 7 × 7 = 1568` entrées.

| Époque | 1 | 2 | 3 |
|---|---|---|---|
| Perte | 0,1680 | 0,0480 | 0,0346 |

Le CNN atteint **98,88 %** en 3 époques, contre 97,58 % pour le MLP en 5 époques.

![Dix images mal classées par le CNN](docs/figures/ex4-erreurs-cnn.png)

**Interprétation.** Le MLP aplatit l'image et perd la position des pixels. Le CNN réutilise les mêmes filtres sur toute l'image et repère des motifs locaux. Les erreurs restantes portent surtout sur des chiffres difficiles à lire. Une version avec Dropout est aussi définie dans le notebook, mais elle n'a pas été entraînée.

## Exécution

```powershell
pip install torch torchvision scikit-learn matplotlib torcheval torchmetrics torchviz jupyterlab
jupyter lab
```

La cellule qui dessine le graphe de calcul demande aussi [Graphviz](https://graphviz.org/download/). `python solve_exercises.py` lance les quatre exercices sans Jupyter. MNIST se télécharge automatiquement dans `data/`.

## Documents

- [Cahier des charges (PDF)](./Cahier-des-charges.pdf)
- [Cahier des charges et résultats du Test 1 (PDF)](./docs/Cahier_des_charges_Test1_PyTorch.pdf)
