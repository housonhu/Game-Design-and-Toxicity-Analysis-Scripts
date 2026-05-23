import pandas as pd
import ast
import nltk
from nltk.corpus import stopwords
nltk.download("stopwords")

# Load dataset
input_file = "cu_remove_corpus.csv"
papers = pd.read_csv(input_file)

# Convert token column from string to list
data_words = papers["cu_remove_text"].apply(ast.literal_eval).tolist()

#  English Standards Stopwords
standard_stopwords = set(stopwords.words("english"))

# Custom stopword list
custom_stopwords = set([
    "youve", "youre", "im", "its", "theyre", "hes", "shes", "theres",
    "ive", "youd", "ill", "theyve", "etc", "tldr", "oh", "hey", "hi",
    "st", "rd", "th", "pm", "nd",

    "game", "games", "player", "players", "play", "playing", "people",
    "go", "get", "like", "even", "though", "although", "gonna",

    "would", "try", "really", "want", "got", "back", "went", "make",
    "much", "give", "become", "also", "every", "everyone", "one", "still",
    "since", "take", "taken", "thing", "use", "way", "team",

    "arent", "cant", "couldnt", "didnt", "doesnt", "dont",
    "hadnt", "hasnt", "havent", "isnt", "shouldnt",
    "wasnt", "werent", "wont", "wouldnt",

    "black", "widow", "aatrox", "blackpanther", "bucky", "groot", "hela",
    "kaisa", "katarina", "missfortune", "mordekaiser", "namor", "nasus",
    "peni", "jeff", "psylocke", "shaco", "spiderman", "spidey", "teemo",
    "ultron", "volibear", "yi", "yone", "yorick", "yuumi", "mantis",
    "panther", "luna"
])

# Combine stopword sets
all_stopwords = standard_stopwords.union(custom_stopwords)

# Remove stopwords
filtered_tokens = [
    [token for token in doc if token.lower() not in all_stopwords]
    for doc in data_words
]

# Save cleaned tokens
papers["tokens_clean_v1"] = filtered_tokens

# Save updated dataset
output_file = "tokens_clean_corpus.csv"
papers.to_csv(output_file, index=False)
print("Stopword filtering done.")