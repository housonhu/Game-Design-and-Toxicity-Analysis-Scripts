import pandas as pd
import gensim
import gensim.corpora as corpora
from gensim.models import CoherenceModel
import ast
import numpy as np
import tqdm
import os


# Load cleaned CSV
input_file = "tokens_clean_corpus.csv"
papers = pd.read_csv(input_file)

data_lemmatized = papers["tokens_clean"].apply(ast.literal_eval).tolist()

# Dictionary and corpus
id2word = corpora.Dictionary(data_lemmatized)

corpus = [
    id2word.doc2bow(text)
    for text in data_lemmatized
]

# Coherence function
def compute_coherence_values(corpus, dictionary, k, a, b):

    lda_model = gensim.models.LdaMulticore(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=100,
        chunksize=100,
        passes=5,
        alpha=a,
        eta=b,
        workers=1
    )

    coherence_model_lda = CoherenceModel(
        model=lda_model,
        texts=data_lemmatized,
        dictionary=dictionary,
        coherence="c_v"
    )

    return coherence_model_lda.get_coherence()

# Hyperparameter grid
min_topics = 2
max_topics = 21
step_size = 1

topics_range = range(min_topics, max_topics, step_size)

alpha = list(np.arange(0.01, 1, 0.3))
alpha += ["symmetric", "asymmetric"]

beta = list(np.arange(0.01, 1, 0.3))
beta += ["symmetric"]

# Validation sets (75% and full corpus)
num_of_docs = len(corpus)

corpus_sets = [
    gensim.utils.ClippedCorpus(corpus, int(num_of_docs * 0.75)),
    corpus
]

corpus_title = ["75% Corpus", "100% Corpus"]

# Store results
model_results = {
    "Validation_Set": [],
    "Topics": [],
    "Alpha": [],
    "Beta": [],
    "Coherence": []
}

# Hyperparameter search loop
if __name__ == "__main__":

    total_iters = len(beta) * len(alpha) * len(topics_range) * len(corpus_title)
    pbar = tqdm.tqdm(total=total_iters)

    for i, val_corpus in enumerate(corpus_sets):

        for k in topics_range:

            for a in alpha:

                for b in beta:

                    try:
                        cv = compute_coherence_values(
                            corpus=val_corpus,
                            dictionary=id2word,
                            k=k,
                            a=a,
                            b=b
                        )

                        model_results["Validation_Set"].append(corpus_title[i])
                        model_results["Topics"].append(k)
                        model_results["Alpha"].append(a)
                        model_results["Beta"].append(b)
                        model_results["Coherence"].append(cv)

                    except MemoryError:

                        print(
                            f"MemoryError at Topics={k}, "
                            f"Alpha={a}, Beta={b}, "
                            f"Corpus={corpus_title[i]}"
                        )

                        model_results["Validation_Set"].append(corpus_title[i])
                        model_results["Topics"].append(k)
                        model_results["Alpha"].append(a)
                        model_results["Beta"].append(b)
                        model_results["Coherence"].append(None)

                    pbar.update(1)

    pbar.close()

# Save results
os.makedirs("./results", exist_ok=True)
output_file = "./results/lda_tuning_results.csv"
pd.DataFrame(model_results).to_csv(output_file, index=False)
print("\n Results saved to", output_file)