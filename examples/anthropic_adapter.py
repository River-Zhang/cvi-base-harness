"""Optional Claude adapter. Install anthropic and set ANTHROPIC_API_KEY."""
import base64
from functools import lru_cache

from anthropic import Anthropic


@lru_cache(maxsize=1)
def client():
    return Anthropic(max_retries=0)


def generate(request):
    content = [{'type': 'text', 'text': request['prompt']}]
    for i, image in enumerate(request['images']):
        content.extend([
            {'type': 'text', 'text': f'IMAGE {i}'},
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                         'data': base64.b64encode(image).decode('ascii')}},
        ])
    options = {}
    if request['reasoning_effort'] != 'omit':
        options.update(thinking={'type': 'adaptive'}, output_config={'effort': request['reasoning_effort']})
    with client().messages.stream(model=request['model'], max_tokens=request['max_output_tokens'],
            system=request['instructions'], messages=[{'role': 'user', 'content': content}], **options) as stream:
        message = stream.get_final_message()
    if message.stop_reason != 'end_turn':
        raise ValueError(f'Incomplete response ({message.stop_reason})')
    return '\n'.join(block.text for block in message.content if block.type == 'text')
