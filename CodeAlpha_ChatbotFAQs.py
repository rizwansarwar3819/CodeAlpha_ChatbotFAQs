"""
CodeAlpha Artificial Intelligence Internship
Task 2: Chatbot for FAQs
---------------------------------------------
Description:
A simple FAQ chatbot that:
 1. Stores a list of FAQs (question/answer pairs).
 2. Preprocesses text using NLTK (tokenization, lowercasing, stopword removal).
 3. Matches the user's question to the most similar FAQ using TF-IDF +
    Cosine Similarity (scikit-learn).
 4. Returns the best matching answer in a simple chat interface.

Author: CodeAlpha Intern
"""

import string
import tkinter as tk
from tkinter import scrolledtext

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------------------------
# Download required NLTK data (only runs once, then cached)
# -------------------------------------------------------------------
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))


# -------------------------------------------------------------------
# FAQ Knowledge Base — Topic: General Tech / Software Support
# (Replace/extend this with your own product's FAQs)
# -------------------------------------------------------------------
FAQ_DATA = [
    ("How do I reset my password?",
     "Go to the login page and click 'Forgot Password'. Enter your registered email "
     "and follow the link sent to your inbox to set a new password."),

    ("How can I create an account?",
     "Click on 'Sign Up' on the homepage, fill in your name, email, and password, "
     "then verify your email address to activate your account."),

    ("What payment methods do you accept?",
     "We accept credit/debit cards, PayPal, and major mobile wallets like JazzCash "
     "and EasyPaisa."),

    ("How do I cancel my subscription?",
     "Go to Account Settings > Billing > Cancel Subscription. Your plan will remain "
     "active until the end of the current billing cycle."),

    ("Is there a free trial available?",
     "Yes! We offer a 14-day free trial with full access to all premium features, "
     "no credit card required."),

    ("How long does shipping take?",
     "Standard shipping takes 3-5 business days, while express shipping takes "
     "1-2 business days."),

    ("How do I track my order?",
     "Once your order ships, you'll receive a tracking link via email. You can also "
     "check order status under 'My Orders' in your account."),

    ("What is your return policy?",
     "You can return any item within 30 days of delivery for a full refund, as long "
     "as it is unused and in original packaging."),

    ("How do I contact customer support?",
     "You can reach our support team via live chat, email at support@example.com, "
     "or call our helpline available 9 AM - 9 PM."),

    ("Do you offer student discounts?",
     "Yes, students with a valid .edu email address get 20% off all premium plans."),

    ("What browsers are supported?",
     "Our platform works best on the latest versions of Chrome, Firefox, Edge, "
     "and Safari."),

    ("How do I update my profile information?",
     "Go to Account Settings > Edit Profile to update your name, email, phone "
     "number, or profile picture."),
]


def preprocess(text: str) -> str:
    """
    Cleans and normalizes text:
    - Lowercases
    - Removes punctuation
    - Tokenizes
    - Removes stopwords
    Returns a cleaned string ready for vectorization.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and t.isalpha()]
    return " ".join(tokens)


class FAQChatbot:
    """
    Core chatbot logic: builds a TF-IDF matrix over all FAQ questions and
    uses cosine similarity to find the closest match to a user's query.
    """

    def __init__(self, faq_data):
        self.questions = [q for q, a in faq_data]
        self.answers = [a for q, a in faq_data]
        self.processed_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    def get_response(self, user_input: str, threshold: float = 0.25) -> str:
        """
        Returns the best matching FAQ answer for the user's input,
        or a fallback message if similarity is below the threshold.
        """
        processed_input = preprocess(user_input)
        if not processed_input.strip():
            return "Could you please rephrase your question?"

        input_vector = self.vectorizer.transform([processed_input])
        similarities = cosine_similarity(input_vector, self.question_vectors)[0]

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < threshold:
            return (
                "I'm sorry, I couldn't find a good match for that question. "
                "Could you try rephrasing, or contact our support team directly "
                "at support@example.com?"
            )

        return self.answers[best_idx]


# -------------------------------------------------------------------
# Simple Tkinter Chat UI
# -------------------------------------------------------------------
class ChatbotApp:
    def __init__(self, root, bot: FAQChatbot):
        self.bot = bot
        self.root = root
        self.root.title("FAQ Chatbot - CodeAlpha")
        self.root.geometry("550x600")
        self.root.configure(bg="#f0f4f8")

        self.build_ui()
        self.display_message("Bot", "Hello! 👋 Ask me anything about orders, "
                                     "accounts, payments, or shipping.")

    def build_ui(self):
        title = tk.Label(
            self.root,
            text="🤖 FAQ Chatbot",
            font=("Segoe UI", 18, "bold"),
            bg="#f0f4f8",
            fg="#2d3a8c",
        )
        title.pack(pady=(15, 0))

        subtitle = tk.Label(
            self.root,
            text="CodeAlpha AI Internship - Task 2",
            font=("Segoe UI", 10),
            bg="#f0f4f8",
            fg="#666666",
        )
        subtitle.pack(pady=(0, 10))

        self.chat_area = scrolledtext.ScrolledText(
            self.root,
            wrap=tk.WORD,
            height=22,
            width=58,
            font=("Segoe UI", 10),
            state="disabled",
            bg="white",
        )
        self.chat_area.pack(padx=15, pady=10)

        input_frame = tk.Frame(self.root, bg="#f0f4f8")
        input_frame.pack(pady=(0, 15), fill="x", padx=15)

        self.entry = tk.Entry(input_frame, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8), ipady=6)
        self.entry.bind("<Return>", lambda event: self.send_message())

        send_btn = tk.Button(
            input_frame,
            text="Send ➤",
            command=self.send_message,
            bg="#2d3a8c",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=12,
            cursor="hand2",
        )
        send_btn.pack(side="right")

    def display_message(self, sender, message):
        self.chat_area.config(state="normal")
        tag = "user" if sender == "You" else "bot"
        self.chat_area.insert(tk.END, f"{sender}: ", tag)
        self.chat_area.insert(tk.END, f"{message}\n\n")
        self.chat_area.tag_config("user", foreground="#2d3a8c", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("bot", foreground="#1a7f37", font=("Segoe UI", 10, "bold"))
        self.chat_area.config(state="disabled")
        self.chat_area.see(tk.END)

    def send_message(self):
        user_text = self.entry.get().strip()
        if not user_text:
            return
        self.display_message("You", user_text)
        self.entry.delete(0, tk.END)

        response = self.bot.get_response(user_text)
        self.display_message("Bot", response)


# -------------------------------------------------------------------
# CLI fallback mode
# -------------------------------------------------------------------
def run_cli():
    bot = FAQChatbot(FAQ_DATA)
    print("=" * 50)
    print("  FAQ Chatbot - CodeAlpha (CLI mode)")
    print("  Type 'quit' to exit")
    print("=" * 50)
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye! 👋")
            break
        print("Bot:", bot.get_response(user_input))


if __name__ == "__main__":
    import sys

    if "--cli" in sys.argv:
        run_cli()
    else:
        bot = FAQChatbot(FAQ_DATA)
        root = tk.Tk()
        app = ChatbotApp(root, bot)
        root.mainloop()
