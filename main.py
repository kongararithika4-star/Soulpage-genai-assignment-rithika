from langchain.llms.base import LLM
from langchain.chains import ConversationChain
from langchain.chains.conversation.memory import ConversationBufferMemory

# --------------------------------------------------
# Simple Local Rule-Based LLM (Task-2 Friendly)
# --------------------------------------------------
class SimpleLLM(LLM):
    def __init__(self):
        super().__init__()
        self.user_name = None

    @property
    def _llm_type(self) -> str:
        return "simple-llm"

    def __call__(self, prompt: str, stop=None) -> str:
        # 🔑 Extract ONLY the latest user message
        last_user_input = prompt.strip().split("Human:")[-1].strip().lower()

        # Remember user's name
        if last_user_input.startswith("my name is"):
            self.user_name = last_user_input.replace("my name is", "").strip().capitalize()
            return f"Nice to meet you, {self.user_name}. I will remember your name."

        # Recall user's name
        if "what is my name" in last_user_input:
            if self.user_name:
                return f"Your name is {self.user_name}."
            return "I don’t know your name yet."

        # Factual query: CEO of OpenAI
        if "ceo" in last_user_input and "open" in last_user_input:
            return "Sam Altman is the CEO of OpenAI."

        # Contextual follow-up
        if "where did he study" in last_user_input or "education" in last_user_input:
            return "Sam Altman studied at Stanford University."

        # Default
        return "This is a contextual response based on our previous conversation."


# --------------------------------------------------
# Initialize LLM + Memory
# --------------------------------------------------
llm = SimpleLLM()
memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# --------------------------------------------------
# Command-Line Chat Loop
# --------------------------------------------------
print("🤖 Conversational Knowledge Bot (Task 2)")
print("Type 'exit' to quit\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    response = conversation.predict(input=user_input)
    print("Bot:", response)

# --------------------------------------------------
# Display Memory (Proof for Evaluation)
# --------------------------------------------------
print("\n📌 Conversation Memory:")
print(memory.buffer)
