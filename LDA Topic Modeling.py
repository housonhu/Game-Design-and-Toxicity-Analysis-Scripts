import os
import ast
import pickle
import pandas as pd
import gensim
import gensim.corpora as corpora
from pprint import pprint
from tqdm import tqdm
import pyLDAvis
import pyLDAvis.gensim_models


# Load dataset
input_file = "tokens_clean_corpus.csv"
papers = pd.read_csv(input_file)

# Parse tokenised text column
data_words = []

for tokens in papers["tokens_clean_v5"]:

    if isinstance(tokens, str):
        try:
            tokens = ast.literal_eval(tokens)
        except Exception:
            tokens = []

    data_words.append(tokens)

# Build dictionary
id2word = corpora.Dictionary(data_words)

# Build bag-of-words corpus
corpus = [
    id2word.doc2bow(text)
    for text in tqdm(data_words, desc="Creating corpus")
]

if __name__ == "__main__":

    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)

    # Train LDA model
    num_topics = 11

    print("\nTraining LDA model...")

    lda_model = gensim.models.LdaMulticore(
        corpus=corpus,
        id2word=id2word,
        num_topics=num_topics,
        random_state=100,
        chunksize=100,
        passes=5,
        iterations=10,
        alpha=0.01,
        eta=0.91,
        workers=2
    )

    print("\nTopic summary:")
    pprint(lda_model.print_topics())

    # Prepare LDAvis
    print("\nPreparing visualisation...")

    vis = pyLDAvis.gensim_models.prepare(lda_model, corpus, id2word)

    vis_path = os.path.join(results_dir, "ldavis_prepared.pkl")

    with open(vis_path, "wb") as f:
        pickle.dump(vis, f)

    pyLDAvis.save_html(
        vis,
        os.path.join(results_dir, "ldavis_prepared.html")
    )

    print("LDAvis saved (HTML + pickle)")

    # Extract topic-word distributions (beta)
    beta_data = []

    for topic_id in range(num_topics):
        for word, prob in lda_model.show_topic(topic_id, topn=30):
            beta_data.append({
                "Topic": topic_id,
                "Word": word,
                "Beta": prob
            })

    beta_df = pd.DataFrame(beta_data)

    beta_df.to_csv(
        os.path.join(results_dir, "lda_topic_words.csv"),
        index=False
    )

    print("Topic-word distributions saved")

    # Extract document-topic distributions (gamma)
    doc_topics = list(lda_model[corpus])

    gamma_data = []

    for doc_idx, topic_probs in enumerate(doc_topics):

        post_id = (
            papers["post_id"].iloc[doc_idx]
            if "post_id" in papers.columns
            else doc_idx
        )

        post_original = (
            papers["post_text"].iloc[doc_idx]
            if "post_text" in papers.columns
            else "[No original text available]"
        )

        tokens = papers["tokens_clean_v5"].iloc[doc_idx]

        if isinstance(tokens, str):
            try:
                tokens = ast.literal_eval(tokens)
            except Exception:
                tokens = []

        post_clean = " ".join(tokens) if tokens else "[No text available]"

        for topic_id, gamma_val in topic_probs:
            gamma_data.append({
                "Post_ID": post_id,
                "Topic": topic_id,
                "Gamma": gamma_val,
                "Post_Clean": post_clean,
                "Post_Original": post_original
            })

    gamma_df = pd.DataFrame(gamma_data)

    # Top posts per topic
    top_posts = (
        gamma_df
        .sort_values(["Topic", "Gamma"], ascending=[True, False])
        .groupby("Topic", as_index=False)
        .head(20)
    )

    top_posts.to_csv(
        os.path.join(results_dir, "lda_top_posts.csv"),
        index=False
    )

    print("Top posts per topic saved")

    # Summary statistics
    gamma_summary = (
        gamma_df.groupby("Topic")["Gamma"]
        .agg(
            Average_Gamma="mean",
            SD_Gamma="std",
            Min_Gamma="min",
            Max_Gamma="max"
        )
        .reset_index()
    )

    gamma_summary["Range_Gamma"] = (
        gamma_summary["Max_Gamma"] - gamma_summary["Min_Gamma"]
    )

    gamma_summary.to_csv(
        os.path.join(results_dir, "lda_average_gamma_per_topic.csv"),
        index=False
    )

    print("Gamma summary saved")