# test_setup.py
from google import genai
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Check key
if not api_key:
    print(" API Key not found")
else:
    print(f"API Key loaded: {api_key[:10]}...")

# Create client
client = genai.Client(api_key=api_key)

# Test message
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Say hello in one sentence."
)

print(f" Gemini works: {response.text}")
print("Setup complete!")


