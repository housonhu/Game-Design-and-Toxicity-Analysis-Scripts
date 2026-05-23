import pandas as pd
import gensim.corpora as corpora
import ast


# Load dataset
input_file = "tokenize_corpus.csv"
papers = pd.read_csv(input_file)

# Convert token column from string to list format
data_words = papers["text_token"].apply(ast.literal_eval).tolist()

# Build dictionary
id2word = corpora.Dictionary(data_words)

# Filter rare and overly common terms
id2word.filter_extremes(no_below=5, no_above=0.80)

filtered_tokens = [
    [token for token in doc if token in id2word.token2id]
    for doc in data_words
]

papers["cu_remove_text"] = filtered_tokens

# Save output
output_file = "cu_remove_corpus.csv"
papers.to_csv(output_file, index=False)
print(f"Saved filtered corpus to: {output_file}")