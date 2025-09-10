

import gradio as gr
from chat_pipeline import answer_query_cached
from chat_pipeline import get_cached_response

def respond(user_input, chat_history):
    """
    gradio chat-like interface expects (message, history)
    We'll append the assistant response to history and return.
    """
    # generate the answer (cached)
    answer = get_cached_response(user_input)

    # append to history (list of [user, assistant] pairs)
    chat_history = chat_history or []
    chat_history.append((user_input, answer))
    return "", chat_history

with gr.Blocks() as demo:
    gr.Markdown("## Healthcare Information Assistant (Educational Demo)")
    gr.Markdown("**Disclaimer:** This is for educational purposes only and not a substitute for professional medical advice.")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Ask a health question...")
    clear = gr.Button("Clear")
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot, queue=False)  # clears chat
    gr.Markdown("**Note:** Do not use this for emergency or diagnostic purposes.")

demo.launch()
