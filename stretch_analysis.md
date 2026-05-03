## Multilingual NER Analysis 
## Overview
This project copares Named Entity Recognition (NER) perfoemance between English and Arabic texts using two multilingual models :spacy (xx_ent_wiki_sm) and XLM_R (Davlan/xlm-roberta-base-wikiann-ner).
The analysis is qualitative because Arabic gold-stanrad are not available.

## Key Results 
English 
- spacy : 93 entities 
-  XLM-R  : 93 entities 
- Both models perform similarly with stable entity extraction and comparable desity.

Arabic
- spacy : 20 entities (low detection)
-  XLM-R  : 64 entities (higher detection)

XLM-R extracts more entities in arabic but may introduce noise due to over-generation .
spacy shows clear under-detection in arabic text 

## Key Insights
- English NER is stable across both models due to high-quality language resources.
- Arabic NER is more Challenging due to lack of capitalization , morphological complexity, and ambiguous entity boundaries.
- XLM-R improves recall in Arabic but may reduce precision .
- spacy struggles with Arabic and under-detects entities significantly.


Multilingual NER models perform well on English but show inconsistent behavior on Arabic. Results suggest that Arabic NLP requires either specialized models or fine-tuning rather than relying solely on general multilingual models.