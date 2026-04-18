import ollama

def add_two_numbers(a: int, b: int) -> int:
    """Adds two numbers together"""
    return a + b

tools = [{
    'type': 'function',
    'function': {
        'name': 'add_two_numbers',
        'description': 'Adds two numbers together',
        'parameters': {
            'type': 'object',
            'properties': {
                'a': {'type': 'integer', 'description': 'The first number'},
                'b': {'type': 'integer', 'description': 'The second number'},
            },
            'required': ['a', 'b'],
        },
    },
}]

messages = [{'role': 'user', 'content': 'What is 5 plus 7?'}]

stream = ollama.chat(
    model='gemma3:1b',
    messages=messages,
    tools=tools,
    stream=True
)

for chunk in stream:
    print(chunk)
