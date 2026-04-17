from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)

documents = ["Delhi is the capital of India", "London is the capital of UK"]

result = embeddings.embed_documents(documents)

print(str(result))
