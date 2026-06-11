# AI FAQ Chatbot 🤖

This project is an AI-powered FAQ Chatbot built using Python, Streamlit, NLTK, and scikit-learn. It processes user queries and compares them against a predefined dataset of frequently asked questions to find the most relevant answer using Natural Language Processing techniques.

## Features

- **Text Preprocessing:** Utilizes NLTK for tokenization, lowercasing, and removing stopwords/punctuation.
- **TF-IDF Vectorization:** Converts both the FAQ dataset and user queries into numerical vectors using `TfidfVectorizer` from scikit-learn.
- **Cosine Similarity:** Calculates the similarity between the user query and the FAQ questions to find the best match.
- **Confidence Score:** Displays the match accuracy as a percentage.
- **Fallback Mechanism:** Returns a graceful "Sorry, I could not find a relevant answer" if the confidence score is below 25%.
- **Modern UI:** A clean and interactive web interface built with Streamlit.

## Project Structure

- `app.py`: The main Streamlit application containing the UI and NLP logic.
- `faq_data.csv`: A dataset of 25 frequently asked questions and their answers related to an online shopping website.
- `requirements.txt`: A list of the required Python libraries.
- `README.md`: This documentation file.

## Setup and Installation

1. **Clone the repository or navigate to the project directory:**
   ```bash
   cd CodeAlpha_FAQChatbot
   ```

2. **Install the required dependencies:**
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **NLTK Data:**
   The necessary NLTK corpora (`punkt`, `stopwords`, `wordnet`) are downloaded automatically when you run the application for the first time.

## How to Run

Launch the Streamlit application using the following command:

```bash
streamlit run app.py
```

This will open a new tab in your default web browser where you can interact with the chatbot.

## Usage

1. Type a question related to online shopping (e.g., "How do I track my order?", "Can I return an item?").
2. Click the "Ask" button.
3. The chatbot will display:
   - A success message if a relevant answer is found.
   - The matched FAQ from the dataset.
   - The answer.
   - A confidence score indicating how well your question matched the FAQ.
