# SPAM / HAM EMAIL CLASSIFICATION 
## Project Overview
This project aims to classify emails into two categorizes **Spam** or **Ham** using a variety of machine learning and deep learning techniques. It demonstrates the workflow of **text preprocessing, feature extraction, model training, evaluation, and visualization** in natural language processing (NLP). It then compares the machine learning and deep learning techniques by their **accuracy**

This project includes two main parts:

1. **Traditional Machine Learning Models** using Scikit-Learn:
   - Logistic Regression  
   - Support Vector Machine (SVM)  
   - Naive Bayes  
   - Decision Tree  
   - K-Nearest Neighbors (KNN)  
   - Random Forest  

2. **Deep Learning Model** using Keras and TensorFlow:
   - Word Embedding layer initialized with **GloVe pre-trained embeddings**
   - Long Short-Term Memory (**LSTM**) network  
   - Fully connected layers for binary classification  

Both methods are evaluated and compared based on accuracy and visualization metrics.

**DATASETS USED:**  
**Dataset**: [190K+ Spam | Ham Email Dataset for Classification](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification)  
**Embedding File**: [GloVe 6B 100d Vectors](https://www.kaggle.com/danielwillgeorge/glove6b100dtxt)
This dataset contains more than **190,000 labeled emails**, making it suitable for robust training and evaluation of both ML and DL models


**OBJECTIVES:**  
- Preprocess and clean the text data.  
- Compare traditional ML models for text classification.  
- Implement a deep learning model using **LSTM** with **GloVe embeddings**.  
- Evaluate and visualize model performance.  

## How to Run the Project:
**Setup Virtual Environment & Downloaded Dependencies**

Create and activate a Python virtual environment to isolate dependencies:

```bash
# Created a virtual environment for the project
# python -m venv spam_env

Activating the virtual environment to ru this project:
# Activate on macOS/Linux
source spam_env/bin/activate

# Activate on Windows
spam_env\Scripts\activate

# Install Required Packages
Install all necessary Python libraries:
pip install -r requirements.txt

# Download Dataset and Embeddings
The SPAM / HAM CSV are in the current working directory, therefore it doesnt need to be installed again.
The Downloaded SPAM/HAM CSV in the #'./data/spam_Emails_data.csv'
And the Downloaded GloVe embeddings and place the glove6B.100d.txt file in the #'.

# Run the Jupyter Notebook
Run the - "jupyter notebook" command
The preprocessing, feature extraction, and training cells must be executed in order.
```

## Methodology

The project began with data preprocessing, where the email dataset was cleaned by converting text to lowercase, removing punctuation, numbers, and stopwords, and applying lemmatization. This ensured that the data was consistent and ready for analysis.

Next, feature extraction was performed using the TF-IDF (Term Frequency–Inverse Document Frequency) technique, which transformed the textual data into numerical vectors. This allowed the models to identify words that were most relevant for distinguishing spam from non-spam messages.

For the modeling phase, both traditional machine learning and deep learning approaches were explored. Traditional models like Logistic Regression, Naive Bayes, and Random Forest were trained using TF-IDF features. Meanwhile, a Long Short-Term Memory (LSTM) model was developed with GloVe word embeddings to capture the contextual meaning of words. The LSTM network architecture included an embedding layer, an LSTM layer for sequential learning, and dense layers with dropout to prevent overfitting.

Finally, all models were evaluated using metrics such as accuracy and confusion matrices. The deep learning model’s training process was also visualized with accuracy and loss curves, helping to compare performance across models and highlight their strengths in classifying spam emails.

## Results and Evaluation
**Traditional Machine Learning Models**

Each of the six classifiers was evaluated using accuracy score and confusion matrices.
The following visualization compares their accuracy performances.
![Accuracy peformances for the models](Screenshots/accuracy_traditional_ml.png)

Confusion Matrix for the six classifiers:
![Confusion Matrix for Logistic Regression and SVM](Screenshots/logistic_svm_cm.png)
![Confusion Matrix for Naive Bayes and Decision Tree](Screenshots/Naive_decisiontree_cm.png)
![Confusion Matrix for KNN and Random Forest](Screenshots/knn_random_cm.png)

Random Forest achieved the highest accuracy at 98.479%, closely followed by Decision Tree and SVM.
These results show that ensemble-based and margin-based models perform very well on structured text data once vectorized properly.


**Deep Learning (LSTM with GloVe)**:

The LSTM model was trained for several epochs using pre-trained GloVe embeddings.
The training and validation performance was visualized through accuracy and loss curves.

Accuracy & Loss Plot Here:
![Accuracy and loss curves](Screenshots/lstm_accuracy-loss.png)

The deep learning model learned semantic relationships within words, making it more adaptable to unseen patterns. Although training took longer, it provided competitive accuracy and generalization ability.

## Key Takeaways:

- Vectorization converts text into numerical form so algorithms can interpret it better.
- Traditional ML models perform exceptionally well with large structured data and TF-IDF.
- Deep Learning (LSTM) does a great job when learning sequential or contextual meaning of text.

Both approaches complement each other for production-ready spam detection systems.

## Future Improvements:
- Implement BERT or DistilBERT for context-aware embeddings.

- Deploy the best-performing model as a Flask or FastAPI web service.

- Experiment with ensemble techniques combining ML and DL predictions.

- Add real-time email classification interface for user interaction.