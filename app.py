import streamlit as st
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Function to extract keywords using TF-IDF
def extract_keywords_tfidf(text, num_keywords=5):
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform([text])
    feature_names = vectorizer.get_feature_names_out()
    scores = X.toarray()[0]
    sorted_indices = np.argsort(scores)[::-1]
    return [feature_names[i] for i in sorted_indices[:num_keywords]]

# Simple text summarization
def summarize_text(text, num_sentences=3):
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text.lower())
    filtered_words = [word for word in words if word.isalnum() and word not in stop_words]
    freq_dist = nltk.FreqDist(filtered_words)
    sentences = sent_tokenize(text)
    sentence_scores = {}
    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in freq_dist:
                sentence_scores[sentence] = sentence_scores.get(sentence, 0) + freq_dist[word]
    sorted_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)
    return sorted_sentences[:num_sentences]

# Question generation
def generate_questions(text, level="easy", num_questions=5):
    sentences = sent_tokenize(text)
    keywords = extract_keywords_tfidf(text, num_questions)
    questions = []
    for keyword in keywords:
        for sentence in sentences:
            if keyword in sentence.lower():
                if level == "easy":
                    question = f"Define {keyword}."
                elif level == "medium":
                    question = f"Explain {keyword} in brief."
                elif level == "hard":
                    question = f"How is {keyword} important in this context?"
                else:
                    question = f"What is {keyword}?"
                questions.append((question, sentence))
                break
    return questions

# Streamlit app layout
st.title("🧠 AI Study Assistant")

text = st.text_area("Enter your study text here:")

if st.button("Generate Output"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        st.subheader("Summary")
        for sentence in summarize_text(text, 3):
            st.write("-", sentence)

        st.subheader("Easy Questions")
        for q, a in generate_questions(text, "easy"):
            st.write("Q:", q)
            st.write("A:", a)

        st.subheader("Medium Questions")
        for q, a in generate_questions(text, "medium"):
            st.write("Q:", q)
            st.write("A:", a)

        st.subheader("Hard Questions")
        for q, a in generate_questions(text, "hard"):
            st.write("Q:", q)
            st.write("A:", a)
