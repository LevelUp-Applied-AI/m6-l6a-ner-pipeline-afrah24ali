import spacy
import pandas as pd
from transformers import pipeline 
import re 

spacy_model = spacy.load("xx_ent_wiki_sm")
hf_ner = pipeline("ner", model="Davlan/xlm-roberta-base-wikiann-ner",aggregation_strategy ="simple")
df=pd.read_csv("data/climate_articles.csv")

def is_arabic(text):
    return bool(re.search(r'[\u0600-\u06FF]', str(text)))

df["language"] = df["text"].apply(lambda x :"ar"if is_arabic(x)else "en")

df_en = df[df["language"]=="en"].head(20)
df_ar = df[df["language"]=="ar"].head(20)

def normalize_label(label):
    if "PER" in label :
        return "PERSON"
    elif "ORG" in label:
        return "ORG"
    elif "LOC" in label:
        return "LOC"
    elif "DATE" in label:
        return "DATE"
    else :
        return "OTHER"

def extract_hf(text):
    results =hf_ner(text)
    entities = [(ent["word"], normalize_label(ent["entity_group"])) for ent in results]
    return entities 


def extract_spacy(text):
    if not isinstance(text,str):
        return[]
    
    doc = spacy_model(text)
    return [(ent.text,normalize_label(ent.label_)) for ent in doc.ents]



def compute_stats(texts,extractor):
    all_entities =[]
    total_words = 0
    no_entity_count=0

    for t in texts: 
        ents = extractor(t)

        if len(ents)==0:
            no_entity_count +=1

        all_entities.extend(ents)
        total_words+=len(t.split())

    if len(all_entities)==0:
        return {
        "total_entities": 0,
        "counts": {},
        "density":0,
        "examples":[],
        "no_entity_rate": 1
    }   


    df_ents = pd.DataFrame(all_entities,columns=["text","label"]) 
    counts = df_ents["label"].value_counts().to_dict()
    total_entities= len(all_entities)
    density = (total_entities/total_words)*100 if total_words>0 else 0

    examples =[
        {
            "text":e[0], "label":e[1]}
         for e in df_ents.head(3).values.tolist()]
    
    print("MODEL RUNNING ON:", len(texts))
    print("SAMPLE TEXT:", texts[0][:50])

    return {
        "total_entities": total_entities,
        "counts": counts,
        "density":round(density,2),
        "examples":examples,
        "no_entity_rate": round(no_entity_count/len(texts),2)
    }   



results =[]
for lang,subset in [("English", df_en),("Arabic", df_ar)]:
    texts = subset["text"].tolist()

    spacy_stats =compute_stats(texts,extract_spacy)
    results.append ({
        "Language": lang,
        "Model":"spaCy",
        ** spacy_stats
    })

    hf_stats = compute_stats(texts,extract_hf)
    results.append({
        "Language":
        lang,
        "Model":"XLM-R",
        **hf_stats
    })
results_df = pd.DataFrame(results)
counts_df= pd.json_normalize (results_df["counts"]).fillna(0)

final_df = pd.concat([
    results_df.drop(columns=["counts"]),
    counts_df
], axis =1)

final_df.to_csv("ner_comparison_results.csv", index=False)

print(final_df)