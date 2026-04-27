"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

from email.mime import text

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline
import unicodedata
import re

def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset."""
    df = pd.read_csv(filepath)
    return df


def explore_data(df):
    """Summarize basic corpus statistics. """
    text_lengths = df["text"].fillna("").apply(lambda x:len(str(x).split()))
    return {
        "shape": df.shape,
        "lang_counts": df["language"].value_counts().to_dict(),
        "category_counts":df["category"].value_counts().to_dict(),
        "text_length_stats": {
            "mean":text_lengths.mean(),
            "min":text_lengths.min(),
            "max":text_lengths.max()
        }

    }
    
def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis."""
    normalized_text =unicodedata.normalize("NFC",text)
    doc = nlp(normalized_text)
    tokens = []
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        tokens.append(token.lemma_.lower())
    return tokens


def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER."""
    df_en =df[df["language"] =="en"]
    results = []
    for idx,row in df_en.iterrows():
        text = row["text"]
        doc = nlp(text)
        for ent in doc.ents:
            results.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })
    return pd.DataFrame(results)


def extract_hf_entities(df, ner_pipeline):
    """Extract named entities from English texts using Hugging Face NER."""
    
    df_en = df[df["language"] == "en"]
    results = []
    for idx, row in df_en.iterrows():
        text_id = row["id"]
        text = row["text"]
        entities =ner_pipeline(text)
        current_entity=None
        for ent in entities:
            word = ent["word"]
            label =ent["entity"]
            start = ent["start"]
            end = ent["end"]
            if word.startswith("##") :
                if current_entity :
                   current_entity["entity_text"] += word[2:]
                   current_entity["end_char"] = end
                continue
            clean_label = label.replace("B-","").replace("I-","")
            if current_entity:
                results.append(current_entity)
            current_entity = {
                "text_id": idx,
                "entity_text": word.replace("##",""),
                "entity_label": clean_label,
                "start_char": start,
                "end_char": end}

    if current_entity:
        results.append(current_entity)
    return pd.DataFrame(results)


def compare_ner_outputs(spacy_df, hf_df):

    """Compare entity extraction results from spaCy and Hugging Face."""
    total_spacy = len(spacy_df)
    total_hf = len(hf_df)
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()
    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    print ("===NER COMPARISON SUMMARY===")
    print(f"Total spaCy entities: {total_spacy}")
    print(f"Total HF entities: {total_hf}")
    print(f"overlap (both systems): {len(both)}")
    print(f"spaCy-only: {len(spacy_only)}")
    print(f"HF-only: {len(hf_only)}")
    return {
        "both": both,
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": total_spacy,
        "total_hf": total_hf,
        "spacy_only": spacy_only,
        "hf_only": hf_only
    }

def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations."""
    pred_set = set(zip(predicted_df["text_id"], predicted_df["entity_text"], predicted_df["entity_label"]))
    gold_set = set(zip(gold_df["text_id"], gold_df["entity_text"], gold_df["entity_label"]))
    tp = len(pred_set&gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = ( 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0 )
    return {
       "precision": precision,
        "recall": recall,
        "f1": f1}


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")
        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")
