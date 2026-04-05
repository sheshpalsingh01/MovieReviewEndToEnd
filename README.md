# Movie Review Sentiment Analysis (Simple RNN)
![alt text](<Screenshot from 2026-04-05 21-59-02.png>)
This project is a simple movie review sentiment analysis app built using TensorFlow/Keras and Streamlit. It loads a pre-trained RNN model to classify user-provided movie reviews as positive or negative.

## Project Files

- `app.py` - Streamlit application script for user input, preprocessing, prediction, and display.
- `03_imdb_rnn_model.h5` - Saved Keras model trained on the IMDB dataset.
- `01_Embedding.ipynb` - Notebook for embedding layer experiments.
- `02_movies_review.ipynb` - Notebook for the movie review sentiment model training and evaluation.
- `03_prediction.ipynb` - Notebook for making predictions with the trained model.

## Setup

1. Create and activate a Python environment (recommended):

```bash
conda create -n movie-sentiment python=3.11 -y
conda activate movie-sentiment
```

2. Install required packages. If you do not have a project requirements file in this folder, install the following dependencies:

```bash
pip install tensorflow streamlit numpy
```

## Run the App

From the `04_Movies_review(Simple RNN)` folder, run:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Usage

- Enter a movie review in the text area.
- Click `Predict Sentiment`.
- The app displays whether the review is predicted as `positive` or `negative`, along with confidence.

## Notes

- The app uses the IMDB dataset word index for text preprocessing.
- Reviews are tokenized using the same vocabulary as the IMDB dataset and padded to length 500.
- The model output threshold is 0.5 for positive sentiment.
