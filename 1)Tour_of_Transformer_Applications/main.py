from transformers import pipeline
import pandas as pd

text= """Dear Amazon, last week I ordered an Optimus Prime action figure from your online store in Germany. 
  Unfortunately, when I opened the package, I discovered to my horror that I had been
  sent an action figure of Megathron instead! As a lifelong enemy of the Deceptions, I hope you can
  understand my dilema. To resolve the issue, I demand an exchange of Megatron for the Optimus Prime figure
  I ordered. Enclosed are copies of my records concerning this purchase. I expect to hear from you soon. Sincerely, Bumblebee."""

# Text Classification

classifier = pipeline("text-classification")

outputs = classifier(text)
table_classification=pd.DataFrame(outputs)
#print(table_classification)

# Named entity recognition 

ner_tagger = pipeline("ner",aggregation_strategy="simple")
outputs = ner_tagger(text)
entity_recognition_table=pd.DataFrame(outputs)
#print(entity_recognition_table)
"""ORG-organisation
LOC-location
PER-person
MISC-miscellaneous (sonstiges)
"""

#Question Answering

reader=pipeline("question-answering")
question="What does the customer want?"
outputs = reader(question=question,context=text)
answer=pd.DataFrame([outputs])
print(answer)