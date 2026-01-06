#!/usr/bin/env python
# coding: utf-8

# # PROJECT 2 - (COMP-5313 FA)

# # SPAM / HAM EMAIL CLASSIFICATION PROJECT
# This project classifies emails into **Spam** or **Ham** using both traditional ML models and a Deep Learning approach with GloVe embeddings.
# GPU acceleration is enabled, and all dependencies are installed in a virtual environment.

# ## Creating a virtual environment and installing dependencies

#python3 -m venv venv
#get_ipython().system('source spam_env/bin/activate')
#get_ipython().system('pip install --upgrade pip')
#get_ipython().system('pip install numpy pandas matplotlib seaborn scikit-learn tensorflow keras nltk kaggle')


# In[24]:


# Import libraries


# In[25]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')


# In[26]:


print(sns.__version__)


# ## Download datasets using Kaggle API
# Here I Setup the Kaggle API and create an **API token**.
# Uploaded the `kaggle.json` file into my current working directory.
# Downloaded the **Spam/ham Dataset** aswell as the **GloVe embeddings** and unzipped the files.

# In[27]:


# Download Spam/Ham Email Dataset
#!kaggle datasets download -d meruvulikith/190k-spam-ham-email-dataset-for-classification
#!unzip -q 190k-spam-ham-email-dataset-for-classification.zip -d ./data

# Download GloVe embeddings
#!kaggle datasets download -d danielwillgeorge/glove6b100dtxt
#!unzip -q glove6b100dtxt.zip -d ./glove


# ## Load Dataset CSV

# In[28]:


df = pd.read_csv('./data/spam_Emails_data.csv') 
#Overview of the dataset.csv file
df.head()
df.info()
df['label'].value_counts()


# In[29]:


#Providing Data info and handling missing values
print(df.info())
print("\nMissing Values:\n", df.isna().sum())


# In[30]:


# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Clean text function
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)   # Remove URLs
    text = re.sub(r'[^a-z\s]', '', text)                # Remove punctuation & digits
    text = " ".join([lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words])
    return text

# Applying text cleaning
df['clean_text'] = df['text'].apply(clean_text)

# Cleaning and encoding labels
df['label'] = df['label'].str.strip().str.lower().map({'ham': 0, 'spam': 1})
df.dropna(subset=['label'], inplace=True)
df.head()


# ## Train and Test Split

# In[31]:


# Split into features and labels
X = df['clean_text']
y = df['label']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[32]:


# Vectorize text
vectorizer = TfidfVectorizer(
    max_features=2000, 
    ngram_range=(1, 1), 
    stop_words='english'
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier()
}

# Train, predict, and evaluate models
results = {}
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")

# Plot results
plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.xticks(rotation=45)
plt.ylabel("Accuracy")
plt.title("Traditional ML Model Comparison")
plt.show()


# In[33]:


## Ploting Confusion metrics for the Traditional ML Evaluations
# Confusion matrices
for name, model in models.items():
    preds = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.show()


# ## Deep Learning Approach with GloVe Embeddings
# Here trained a neural network using pre-trained **GloVe** word vectors (100 dimensions).

# In[34]:


# Tokenize text
tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Pad sequences
max_len = 100
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

# Loading GloVe embeddings
embedding_index = {}
with open('glove/glove.6B.100d.txt', encoding='utf8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        vector = np.asarray(values[1:], dtype='float32')
        embedding_index[word] = vector

# Create embedding matrix
embedding_dim = 100
word_index = tokenizer.word_index
embedding_matrix = np.zeros((len(word_index) + 1, embedding_dim))
for word, i in word_index.items():
    embedding_vector = embedding_index.get(word)
    if embedding_vector is not None:
        embedding_matrix[i] = embedding_vector


# ## Model Build

# In[35]:


# Build LSTM model
model_dl = Sequential([
    Embedding(
        input_dim=len(word_index) + 1,
        output_dim=embedding_dim,
        weights=[embedding_matrix],
        input_length=max_len,
        trainable=False
    ),
    LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

# Compile model
model_dl.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model_dl.summary()


# ## Traning the Deep Learning Model

# In[36]:

y_train_dl = y_train.values
y_test_dl = y_test.values

# Train the deep learning model
history = model_dl.fit(
    X_train_pad, 
    y_train_dl, 
    epochs=3, 
    batch_size=128, 
    validation_data=(X_test_pad, y_test_dl)
)

# ## Evaluate the Deep Learning Model

# In[37]:

# Evaluate predictions
y_pred_dl = (model_dl.predict(X_test_pad) > 0.5).astype("int32")
acc_dl = accuracy_score(y_test_dl, y_pred_dl)
print(f"Deep Learning Model Accuracy: {acc_dl:.4f}")

# Evaluate directly on test set
loss, acc = model_dl.evaluate(X_test_pad, y_test_dl, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {acc:.4f}")

# Plot accuracy and loss trends
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('LSTM Model - Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('LSTM Model - Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()