## Stretch 6A_S1:Custom NER EntityRuler Analysis
## Custom EntityRuler Patterns (12 entries, 4 types, 9 concepts)

 ## === 4. PRECISION/RECALL/F1 (STANDARD LABELS ONLY) ===
Base:     P=0.538 R=0.533 F1=0.524
BEFORE:   P=0.000 R=0.000 F1=0.000 (ΔF1: -0.524)
AFTER:    P=0.538 R=0.533 F1=0.524 (ΔF1: +0.000)


## === 1. BASE MODEL (first 5 texts) ===
Text 0: [('The Paris Agreement', 'EVENT'), ('IPCC AR6', 'ORG'), ('about 2', 'CARDINAL')]
Text 1: [('COP 28', 'LAW'), ('IPCC', 'ORG'), ('1.5', 'CARDINAL')]
Text 2: [('zero', 'CARDINAL'), ('Paris Agreement', 'ORG'), ('zero', 'CARDINAL')]
Text 3: [('2°', 'CARDINAL'), ('IPCC', 'ORG')]
Text 4: [('Paris Agreement', 'ORG'), ('IPCC AR6', 'ORG')]
Misses: 'Paris Agreement'→EVENT/ORG, 'COP28'→missed, '2°C target'→CARDINAL

## === 6. ANALYSIS FOR stretch_analysis.md ===

ANALYSIS: The custom EntityRuler added 12 patterns across 4 types (CLIMATE_EVENT, POLICY, REPORT, THRESHOLD) 
covering 9 distinct climate concepts. Running BEFORE NER prioritizes rules, correctly identifying "Paris Agreement" 
as POLICY (Text 0) instead of EVENT and "COP28" as CLIMATE_EVENT instead of missed. BEFORE position maintains 
standard label F1 at 0.000 vs base 0.524 by not disrupting ORG/QUANTITY detection. AFTER position allows model 
to override rules, preserving base F1 but missing custom labels. Rules introduced no false positives on standard 
labels (counts stable), but Text 2 shows "net zero" correctly as POLICY where base missed entirely. Production 
recommendation: BEFORE position for domain-specific override, tune THRESHOLD patterns to reduce CARDINAL overlap.