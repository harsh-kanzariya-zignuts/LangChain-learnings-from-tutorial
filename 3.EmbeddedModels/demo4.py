from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "New Delhi is the capital of India",
    "Gandhinagar is the capital of Gujarat",
    "We live in Gandhinagar",
    "Summer season is at it's peak",
]

docs_embeddings = embeddings.embed_documents(documents)

# question = "What is the capital of Gujarat"
question = "Tell me about the season"

question_embedding = embeddings.embed_query(question)

scores = cosine_similarity([question_embedding], docs_embeddings)[0]

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(scores)
print(f"Question: {question}")
print(f"Answer: {documents[index]}")
print(f"Score is: {score}")
