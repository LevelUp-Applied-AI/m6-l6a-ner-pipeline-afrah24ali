import pandas as pd
import numpy as np
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics.pairwise import cosine_similarity


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset."""
    df = pd.read_csv(filepath)
    return df

def prepare_texts(df):
    """ Select English and Arabic texts"""

    english_df =df[df["language"]=="en"]
    arabic_df = df[df["language"]== "ar"]

    english_texts = english_df["text"].head(10).tolist()
    arabic_texts = arabic_df["text"].head(10).tolist()

    return english_texts,arabic_texts


def load_model():
    """Load multilingual BERT model and tokenizer"""

    model_name ="bert-base-multilingual-cased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    return tokenizer,model

def get_embedding(text,tokenizer,model):
    """Generate embedding for one text"""

    input=tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs=model(**input)
    embedding = outputs.last_hidden_state.mean(dim=1)

    return embedding.squeeze().numpy()    

def generate_embeddings(texts,tokenizer,model):
    """Generate embeddings for a list of texts"""

    embeddings =[]
    
    for text in texts:
        embedding = get_embedding(text,tokenizer,model)
        embeddings.append(embedding)

    return embeddings 

def compute_similarity_matrix(all_embeddings):
    """Compute cosine similarity matrix"""

    similarity_matrix = cosine_similarity(all_embeddings)

    return similarity_matrix


def create_labels(english_texts,arabic_texts):
    """Create short labels for heatmap"""

    labels =[]

    for text in english_texts:
        labels.append("EN: " + text[:40])

    for text in arabic_texts:
        labels.append("AR: " + text[:40])    

    return labels

def plot_heatmap(similarity_matrix,labels):
    """Visualize cosine similarity heatmap"""

    plt.figure(figsize =(14,12)) 

    sns.heatmap(
        similarity_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="coolwarm"
    )   

    plt.title("Cross_Lingual Similarity Heatmap")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig("similarity_heatmap.png")
    plt.show()


def main():
    print("Loading datast")
    df=load_data()

    print ("Preparing texts")
    english_texts,arabic_texts =prepare_texts(df)

    print ("Loading multilingual BERT")
    tokenizer,model =load_model()

    print ("Generating English embeddings")    
    english_embeddings = generate_embeddings(
        english_texts,
        tokenizer,
        model
    )

    print("Generating Arabic embeddings")
    arabic_embeddings = generate_embeddings(
    arabic_texts,
    tokenizer,
    model
    )

    all_embeddings=english_embeddings+arabic_embeddings

    print ("Computing similarity matrix")
    similarity_matrix=compute_similarity_matrix(all_embeddings)

    labels =create_labels(english_texts,arabic_texts)
    print ("Createing heatmap")

    plot_heatmap(similarity_matrix,labels)
    print ("DONE")

if __name__ == "__main__":
   main()





    


