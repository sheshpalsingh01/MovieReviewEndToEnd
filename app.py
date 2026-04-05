import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# load the dataset word index
word_index=imdb.get_word_index()
reverse_word_index={value:key for key,value in word_index.items()}

# load the pre-trained model with ReLu activation function
model=load_model('03_imdb_rnn_model.h5')

# step2 helper function to preprocess the input review
def preprocess_text(text):
    # convert text to lowercase and split into words
    words=text.lower().split()
    # convert words to integers based on the word index
    encoded_review=[word_index.get(word, 0) for word in words]
    # pad the sequence to a fixed length (e.g., 500)
    padded_sequence=sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_sequence

#step 3 prediction function
def predict_review(text):
    preprocessed_review=preprocess_text(text)
    prediction=model.predict(preprocessed_review)[0][0]
    sentiment='positive' if prediction>=0.5 else 'negative'
    return sentiment, prediction

# step 4 User input review and Prediction
# example_review="This movie was fantastic! I really enjoyed it."
# sentiment, confidence=predict_review(example_review)
# print(f"Review: {example_review}")
# print(f"Predicted Sentiment: {sentiment} (Confidence: {confidence:.2f})")

# Design the Steamlit app
import streamlit as st

st.title('Movie Review Sentiment Analysis')
# User input
user_review=st.text_area('Enter your movie review here:')
if st.button('Predict Sentiment'):
    if user_review:
        sentiment, confidence=predict_review(user_review)
        
        st.success(f"Predicted Sentiment: {sentiment} (Confidence: {confidence:.2f})")
        st.write(f"Review: {user_review}")
    else:
        st.write("Please enter a review to predict its sentiment.")
        
