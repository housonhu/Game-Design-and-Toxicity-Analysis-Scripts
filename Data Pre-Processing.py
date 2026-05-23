import pandas as pd
import nltk
from nltk.corpus import stopwords
from gensim.utils import simple_preprocess
nltk.download("stopwords")

# Load dataset
input_file = "corpus.csv"
output_file = "tokenize_corpus.csv"

papers = pd.read_csv(input_file)

text_column = "spell_check_text"
new_column = "text_cleaned"

# Stopword list
stop_words = set(stopwords.words("english"))

# Text preprocessing function
def preprocess_text(text):

    tokens = simple_preprocess(str(text), deacc=True)
    tokens = [word for word in tokens if word not in stop_words]

    return tokens

# Tokenise and Clean
papers["tokens"] = papers[text_column].apply(preprocess_text)
papers[new_column] = papers["tokens"].apply(lambda x: " ".join(x))

# Save output
papers.to_csv(output_file, index=False)

print("Cleaning complete.")
print("Example output:")
print(papers[new_column].iloc[0])