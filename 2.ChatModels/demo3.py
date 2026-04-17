from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(  # pyright: ignore[reportCallIssue]
    repo_id="MiniMaxAI/MiniMax-M2.7",
    # repo_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    task="text-generation",
    max_new_tokens=500,
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the Capital of India?")

print(result.content)
