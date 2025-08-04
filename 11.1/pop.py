from transformers import MarianMTModel, MarianTokenizer

# Load pre-trained English-to-French translation model
model_name = "Helsinki-NLP/opus-mt-en-fr"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

# Function to translate text
def translate(text):
    tokens = tokenizer([text], return_tensors="pt", padding=True, truncation=True)
    translated_tokens = model.generate(**tokens)
    translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    return translated_text

# Example usage
english_text = "Hello, how are you?"
french_translation = translate(english_text)

print("English:", english_text)
print("French:", french_translation)