import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

# -----------------------------------------------------------------------------
# 1. Initialization and Setup
# -----------------------------------------------------------------------------
# Download necessary NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

# Initialize the lemmatizer
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# -----------------------------------------------------------------------------
# 2. Data Loading and Preprocessing Functions
# -----------------------------------------------------------------------------
@st.cache_data
def load_faq_data():
    """Load the FAQ dataset from the CSV file."""
    try:
        df = pd.read_csv("faq_data.csv")
        return df
    except FileNotFoundError:
        st.error("Error: faq_data.csv not found. Please ensure the file exists in the same directory.")
        return pd.DataFrame()

def preprocess_text(text):
    """
    Preprocess the input text using NLTK:
    1. Lowercase the text.
    2. Tokenize the text.
    3. Remove punctuation and stop words.
    4. Lemmatize the tokens.
    """
    if pd.isna(text):
        return ""
    
    # Lowercase
    text = str(text).lower()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove punctuation and stop words, then lemmatize
    processed_tokens = []
    for token in tokens:
        if token not in string.punctuation and token not in stop_words:
            processed_tokens.append(lemmatizer.lemmatize(token))
            
    # Join the processed tokens back into a single string
    return " ".join(processed_tokens)

# -----------------------------------------------------------------------------
# 3. Model Training / Vectorization
# -----------------------------------------------------------------------------
@st.cache_resource
def train_tfidf_model(df):
    """
    Train the TF-IDF vectorizer on the preprocessed FAQ questions.
    Returns the vectorizer and the TF-IDF matrix for the questions.
    """
    # Preprocess all questions in the dataset
    processed_questions = df['Question'].apply(preprocess_text)
    
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()
    
    # Fit and transform the processed questions
    tfidf_matrix = vectorizer.fit_transform(processed_questions)
    
    return vectorizer, tfidf_matrix

# -----------------------------------------------------------------------------
# 4. Streamlit User Interface
# -----------------------------------------------------------------------------
def main():
    # Set page configuration for a modern look
    st.set_page_config(
        page_title="AI FAQ Chatbot",
        page_icon="💬",
        layout="centered"
    )

    # UI Header
    st.title("🛒 E-Commerce AI FAQ Chatbot")
    st.markdown("Welcome! Ask me anything about accounts, orders, shipping, or our policies.")
    st.divider()

    # Load data
    df = load_faq_data()
    if df.empty:
        return

    # Train model (vectorizer)
    vectorizer, tfidf_matrix = train_tfidf_model(df)

    # Form to handle user input and button click
    with st.form("chat_form"):
        user_query = st.text_input("How can I help you today?", placeholder="e.g. How do I track my order?")
        submit_button = st.form_submit_button("Ask")

    # -------------------------------------------------------------------------
    # 5. Prediction / Similarity Calculation
    # -------------------------------------------------------------------------
    if submit_button:
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            # Preprocess the user's query
            processed_query = preprocess_text(user_query)
            
            # Transform the processed query using the trained vectorizer
            query_vector = vectorizer.transform([processed_query])
            
            # Calculate cosine similarity between the query vector and all FAQ question vectors
            similarities = cosine_similarity(query_vector, tfidf_matrix)
            
            # Find the index of the most similar question
            best_match_idx = similarities.argmax()
            
            # Get the highest similarity score (confidence score)
            best_match_score = similarities[0, best_match_idx]
            
            # Convert score to percentage
            confidence_percentage = best_match_score * 100
            
            st.divider()
            
            # Threshold to determine if the answer is relevant enough
            THRESHOLD = 0.25 # 25% minimum similarity threshold
            
            if best_match_score >= THRESHOLD:
                # Retrieve the matching question and answer
                matched_question = df.iloc[best_match_idx]['Question']
                matched_answer = df.iloc[best_match_idx]['Answer']
                
                # Display the results using modern Streamlit UI elements
                st.success("Relevant answer found!")
                
                # Display confidence score in a metric component
                st.metric(label="Confidence Score", value=f"{confidence_percentage:.1f}%")
                
                st.markdown(f"**Matched FAQ:** {matched_question}")
                
                # Display the answer in an info box
                st.info(f"**Answer:** {matched_answer}")
            else:
                # If confidence is below the threshold
                st.error("Sorry, I could not find a relevant answer.")
                st.metric(label="Confidence Score", value=f"{confidence_percentage:.1f}%", help="Confidence is too low to provide an answer.")

if __name__ == "__main__":
    main()
