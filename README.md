Overview:
The Email Spam Classifier is a Machine Learning project that automatically detects whether an email is Spam or Ham (Not Spam). The project uses Natural Language Processing (NLP) techniques and a Naive Bayes classifier to analyze email content and classify messages accurately.

Features:
Email spam detection using Machine Learning
Text preprocessing and cleaning
TF-IDF feature extraction
Naive Bayes classification algorithm
Model performance evaluation
Real-time email prediction

Technologies Used:
Python
Pandas
NumPy
Scikit-learn
NLTK
Dataset
The project uses the SMS Spam Collection Dataset containing labeled spam and ham messages.

Dataset columns:
v1 → Label (spam/ham)
v2 → Message text
Project Workflow
Load the dataset.
Clean and preprocess email text.
Remove punctuation and stopwords.
Convert text into numerical features using TF-IDF.
Split data into training and testing sets.
Train the Naive Bayes model.
Evaluate model performance.
Predict new email messages.

Installation:
Clone Repository
git clone <repository-url>
cd Email-Spam-Classifier
Install Dependencies
pip install pandas numpy scikit-learn nltk
Running the Project
python spam_classifier.py
Sample Output
Loading dataset...
Preprocessing text...
Training model...

SPAM EMAIL
Model Performance
Algorithm: Multinomial Naive Bayes
Feature Extraction: TF-IDF Vectorization
Accuracy: Approximately 95–98% (depends on dataset)

Project Structure:
Email-Spam-Classifier/
│
├── spam_classifier.py
├── spam.csv
├── requirements.txt
└── README.md

Applications:
Email filtering systems
Cybersecurity solutions
Business communication platforms
Automated spam detection services

Future Enhancements:
Deploy as a web application using Flask or Streamlit
Add support for multiple languages
Use Deep Learning models for improved accuracy
Integrate with email clients for real-time filtering
<img width="533" height="185" alt="Screenshot 2026-06-15 083443" src="https://github.com/user-attachments/assets/686bd9dd-5a42-4602-a3d4-e7d53a175105" />
<img width="367" height="178" alt="Screenshot 2026-06-15 083634" src="https://github.com/user-attachments/assets/976280af-194b-4602-b1a6-6b6edc07e329" />

Conclusion

This project demonstrates the use of Machine Learning and Natural Language Processing techniques to build an effective email spam detection system. The model successfully classifies messages as spam or ham, helping users filter unwanted emails and improve communication security.
