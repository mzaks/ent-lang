# The ten words that are in a text most often.
import re, collections
text = open("syntax.md").read().lower()
for word, count in collections.Counter(re.findall("[a-z]+", text)).most_common(10):
    print(count, word)
