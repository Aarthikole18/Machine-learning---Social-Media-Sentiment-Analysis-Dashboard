import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()

    stopwords = {
        "i","this","is","it","the","a","an","and","to","of","in","very","am"
    }

    words = [word for word in words if word not in stopwords]

    return " ".join(words)