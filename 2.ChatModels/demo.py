from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4")

result = model.invoke("What is the Capital of India?")

print(result.content)
