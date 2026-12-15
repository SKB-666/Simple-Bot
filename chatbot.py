import ollama
print("\nCHATBOT")

while True:
    user_input = input("\nYou: ")
    if user_input == 'exit':
        print("Exiting the chatbot. Goodbye!")
        break

    response = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": user_input}])
    print("\nChatbot:",response["message"]["content"])
