import pandas as pd

data = {
    "text": [
        # POSITIVE
        "I love this app",
        "This app is amazing",
        "Fantastic experience",
        "Very good service",
        "I am very happy",
        "Absolutely love it",
        "Best app ever",
        "Superb performance",
        "Great product",
        "Loved the experience",

        # ADD THESE in NEGATIVE section
"worst app ever",
"this is the worst",
"absolutely terrible",
"i really hate this",
"very very bad",
"extremely poor app",
"worst experience ever",
"bad app",
"not good",
"completely useless",

        # NEUTRAL
        "It is okay",
        "Average performance",
        "Nothing special",
        "Fine product",
        "So so experience",
        "It works",
        "Not bad",
        "Can be improved",
        "Just okay",
        "Normal experience"
    ],
    "sentiment": ["positive"]*10 + ["negative"]*10 + ["neutral"]*10
}

df = pd.DataFrame(data)
df.to_csv("data/social_data.csv", index=False)

print("✅ Dataset created!")