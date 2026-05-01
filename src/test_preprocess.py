from preprocess import clean_text

sample = "I LOVE this product!!! It's AMAZING 😍😍 http://example.com"

cleaned = clean_text(sample)

print("Original:", sample)
print("Cleaned:", cleaned)