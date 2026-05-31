from src.parser.med_parser import parse_med_collection
from src.preprocessing.tokenizer import tokenize_batch
from src.preprocessing.stopword_filter import load_stopwords
from src.preprocessing.stopword_filter import remove_stopwords_batch

docs = parse_med_collection("data/MED.ALL")

tokenized = tokenize_batch(docs)

stopwords = load_stopwords()

filtered = remove_stopwords_batch(
    tokenized,
    stopwords
)

print(len(filtered))
print(filtered[0]["tokens"][:20])