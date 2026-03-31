from llama_cpp import Llama
import datetime
import gradio as gr

# Load the model
def load_model():
    model_path = r"C:\Users\swathishrivenkatesan\Downloads\mistral-7b-instruct-v0.1.Q4_K_M.gguf"
    llm = Llama(
        model_path=model_path,
        n_ctx=32768,
        n_batch=512,
        n_threads=8,
        n_gpu_layers=30,
        f16_kv=True,
        verbose=False
    )
    return llm

# System prompt
system_prompt = (
"You're the NDE assistant who resolve users nde related queries"
)

# Initialize model and chat history
llm = load_model()
chat_history = [{"role": "system", "content": system_prompt}]

# Generate bot reply
def chatbot_interface(user_input):
    chat_history.append({"role": "user", "content": user_input})

    # Handle date queries
    if any(keyword in user_input.lower() for keyword in ["what day", "today's date", "what is the date", "date today"]):
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        assistant_message = f"📅 Today is {today}."
        chat_history.append({"role": "assistant", "content": assistant_message})
        return assistant_message

    # Get response from LLM
    response = llm.create_chat_completion(
        messages=chat_history,
        temperature=0.7,
        max_tokens=1024,
        stream=False
    )
    assistant_message = response["choices"][0]["message"]["content"]
    chat_history.append({"role": "assistant", "content": assistant_message})
    return assistant_message

# Create Gradio UI
chatbot_ui = gr.Interface(
    fn=chatbot_interface,
    inputs=gr.Textbox(lines=2, placeholder="Ask your Bot anything..."),
    outputs=gr.Textbox(label="NDE ASST"),
    title="NDE Bot",
    description="Your AI assistant for NDE-related queries."
)

# Launch app
if __name__ == "__main__":
    chatbot_ui.launch()
