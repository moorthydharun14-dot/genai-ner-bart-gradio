## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:

To develop an interactive NER application that accepts user-provided text, identifies named entities such as persons, organizations, and locations using a fine-tuned NLP model, and displays the recognized entities through a user-friendly Gradio interface.

### DESIGN STEPS:
### STEP 1:

Import the required Python libraries and load the Hugging Face API key and NER endpoint from the .env file.

### STEP 2:

Create the get_completion() function to send the input text to the Hugging Face NER endpoint and process the returned entity information. Create the merge_tokens() function to combine tokenized entity words into complete entities.

### STEP 3:

Create the NER function and develop a Gradio interface with a text input box and highlighted entity output. Add example inputs and launch the application locally.

### PROGRAM:
```
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())

hf_api_key = os.environ['HF_API_KEY']

import requests
import json
import gradio as gr


def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_NER_BASE']):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }

    data = {"inputs": inputs}

    if parameters is not None:
        data.update({"parameters": parameters})

    response = requests.request(
        "POST",
        ENDPOINT_URL,
        headers=headers,
        data=json.dumps(data)
    )

    return response.json()


API_URL = os.environ['HF_API_NER_BASE']


def merge_tokens(tokens):
    merged_tokens = []

    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            merged_tokens.append(token)

    return merged_tokens


def ner(input):
    output = get_completion(
        input,
        parameters=None,
        ENDPOINT_URL=API_URL
    )

    merged_tokens = merge_tokens(output)

    return {
        "text": input,
        "entities": merged_tokens
    }


gr.close_all()

demo = gr.Interface(
    fn=ner,
    inputs=[
        gr.Textbox(
            label="Text to find entities",
            lines=2
        )
    ],
    outputs=[
        gr.HighlightedText(
            label="Text with entities"
        )
    ],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the dslim/bert-base-NER model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew and I live in California",
        "My name is Poli and I work at HuggingFace"
    ]
)

demo.launch(server_port=int(os.environ.get('PORT3', 7860)))
```
### OUTPUT:

<img width="1847" height="852" alt="7a936740-a6c6-45a1-8860-cc50b7f6e4ab" src="https://github.com/user-attachments/assets/038e5bbe-3fc8-4299-a482-8216697200fe" />


### RESULT:
Thus, a Named Entity Recognition (NER) prototype was successfully developed using a fine-tuned NLP model and deployed through the Gradio framework. The application successfully identifies entities such as Person, Organization, and Location from user-provided text through a simple interactive interface.
