from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

result = model.invoke("What is the Capital of India?")

print(result.content)
