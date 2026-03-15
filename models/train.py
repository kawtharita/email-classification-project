import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Chargement des données
data = pd.read_csv("data/spam_dataset_corrected.csv", encoding='latin-1')[['email', 'label']]
data.columns = ['label', 'email']

# Nettoyage des emails (suppression des caractères non alphabétiques)
def clean_email(text):
    # Enlever les caractères spéciaux, chiffres, et garder seulement les lettres et les espaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# Appliquer le nettoyage à la colonne 'email'
data['email'] = data['email'].apply(clean_email)

# Vérification des emails après nettoyage
print(data.head())

# Conversion des labels 'ham' et 'spam' en valeurs numériques
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Vectorisation des emails avec CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['email'])
y = data['label']

# Diviser les données en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraînement du modèle Naive Bayes
model = MultinomialNB()
model.fit(X_train, y_train)

# Prédictions et évaluation
y_pred = model.predict(X_test)

# Affichage du rapport de classification
print("Classification Report :")
print(classification_report(y_test, y_pred))

# Affichage de la matrice de confusion
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix :")
print(cm)

# Graphique de la matrice de confusion
plt.figure(figsize=(6,6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.xticks([0, 1], ['ham', 'spam'])
plt.yticks([0, 1], ['ham', 'spam'])
plt.show()
