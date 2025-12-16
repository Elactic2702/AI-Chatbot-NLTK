import nltk
import string
import tkinter as tk
from tkinter import scrolledtext
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# -------------------------
# NLTK downloads
# -------------------------
nltk.download('punkt')
nltk.download('wordnet')

# -------------------------
# NLP preprocessing
# -------------------------
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in string.punctuation]
    return tokens

# -------------------------
# Synonym helper for greetings
# -------------------------
def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name())
    return synonyms

def check_greeting(user_input):
    greetings = ["hi", "hello", "hey"]
    tokens = nltk.word_tokenize(user_input.lower())
    for token in tokens:
        for greet in greetings:
            if token in get_synonyms(greet):
                return True
    return False

# -------------------------
# Knowledge Base & Corpus
# -------------------------
corpus = [
    "hello hi hey",
    "my name is ai chatbot",
    "i am an ai chatbot built using python and nltk",
    "artificial intelligence is the ability of machines to think and learn",
    "machine learning is a subset of artificial intelligence",
    "natural language processing helps machines understand human language",
    "java is a high-level programming language",
    "i am sorry to hear that you are sad",
    "i am here to help you feel better",
    "this chatbot uses tf idf for response matching",
    "this project demonstrates tokenization lemmatization and tf idf",
    "you can ask me about ai machine learning nlp date and time"
]


vectorizer = TfidfVectorizer(tokenizer=preprocess)
tfidf_matrix = vectorizer.fit_transform(corpus)

# -------------------------
# Response generator
# -------------------------
def generate_response(user_input):
    user_input = user_input.lower()

    # ---------- Synonym-aware greetings ----------
    if check_greeting(user_input):
        return "Hello! 😊 How can I help you?"

    # ---------- Rule-based date & time ----------
    if "time" in user_input:
        return f"The current time is {datetime.now().strftime('%H:%M:%S')}"
    if "date" in user_input:
        return f"Today's date is {datetime.now().strftime('%d-%m-%Y')}"

    # ---------- TF-IDF based response ----------
    user_tfidf = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_tfidf, tfidf_matrix)
    best_match = similarity.argmax()

    # ---------- Fallback ----------
    if similarity[0][best_match] < 0.2:
        return "Sorry, I didn't understand that. Can you rephrase?"

    # ---------- Friendly responses ----------
    responses = {
    0: "Hello! 😊",
    1: "I am an AI chatbot.",
    2: "I am built using Python and NLTK.",
    3: "Artificial Intelligence enables machines to think and learn.",
    4: "Machine Learning is a subset of AI.",
    5: "NLP helps machines understand human language.",
    6: "Java is a high-level programming language.",
    7: "I’m sorry you are feeling sad. I’m here for you.",
    8: "I’m here to help you feel better.",
    9: "This chatbot uses TF-IDF for smart responses.",
    10: "This project demonstrates NLP techniques.",
    11: "You can ask me about AI, ML, NLP, date, and time."
}

    return responses.get(best_match, corpus[best_match])

# -------------------------
# GUI Functions
# -------------------------
def send_message():
    user_input = user_entry.get()
    if user_input.strip() == "":
        return

    timestamp = datetime.now().strftime('%H:%M:%S')
    chat_area.insert(tk.END, f"[{timestamp}] You: {user_input}\n", 'user')
    response = generate_response(user_input)
    chat_area.insert(tk.END, f"[{timestamp}] Bot: {response}\n\n", 'bot')

    # Log chat
    with open("chat_log.txt", "a") as file:
        file.write(f"[{timestamp}] User: {user_input}\n[{timestamp}] Bot: {response}\n\n")

    user_entry.delete(0, tk.END)
    chat_area.yview(tk.END)

# -------------------------
# Tkinter Window
# -------------------------
window = tk.Tk()
window.title("Next-Level AI Chatbot (NLTK + TF-IDF)")
window.geometry("550x600")

# Chat display
chat_area = scrolledtext.ScrolledText(window, wrap=tk.WORD, font=("Arial", 11))
chat_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
chat_area.insert(tk.END, "🤖 AI Chatbot\nType your message below...\n\n")

# Color tags for messages
chat_area.tag_config('user', foreground='blue')
chat_area.tag_config('bot', foreground='green')

# User input
user_entry = tk.Entry(window, font=("Arial", 12))
user_entry.pack(padx=10, pady=5, fill=tk.X)

# Send button
send_button = tk.Button(window, text="Send", font=("Arial", 11), command=send_message)
send_button.pack(pady=5)

# Enter key binding
window.bind('<Return>', lambda event: send_message())

# Start GUI
window.mainloop()
