from ollama import chat

stream = chat(
    model='gpt-oss:20b',
    messages=[{'role': 'user', 'content': 'Why fundrate arbitrage in crypto is safer than other strategies?'}],
    stream=True,
)

for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)