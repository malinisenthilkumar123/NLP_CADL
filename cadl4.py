# CADL4: Topic Modeling with LDA
import gensim
from gensim import corpora
from nltk.corpus import stopwords
import nltk
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
import webbrowser

# Download stopwords if not already downloaded
nltk.download('stopwords')

# Sample text corpus
corpus = [
    "AI and machine learning are revolutionizing healthcare.",
    "Renewable energy sources are key to fighting climate change.",
    "The stock market fluctuates based on economic and political news.",
    "Yoga and meditation are becoming popular for mental health.",
    "Mars missions are advancing space exploration and technology."
]

# Preprocessing
stop_words = stopwords.words('english')
texts = [[word.lower() for word in doc.split() if word.lower() not in stop_words] for doc in corpus]

# Dictionary and Corpus
dictionary = corpora.Dictionary(texts)
doc_term_matrix = [dictionary.doc2bow(text) for text in texts]

# LDA Model
lda_model = gensim.models.LdaModel(
    doc_term_matrix, 
    num_topics=3, 
    id2word=dictionary, 
    passes=15
)

# Print topics
print("🔹 Topics Identified")
for idx, topic in lda_model.print_topics(num_words=5):
    print(f"Topic {idx}: {topic}")

# Visualization with pyLDAvis
vis = gensimvis.prepare(lda_model, doc_term_matrix, dictionary)

# Save visualization to HTML file
output_file = "lda_visualization.html"
pyLDAvis.save_html(vis, output_file)
print(f"✅ LDA visualization saved as {output_file}")

# Open automatically in default browser
webbrowser.open(output_file)