import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet


def get_wordnet_pos(treebank_tag: str):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    if treebank_tag.startswith('V'):
        return wordnet.VERB
    if treebank_tag.startswith('N'):
        return wordnet.NOUN
    if treebank_tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN


def build_custom_stop_words():
    return set([
        'about','above','across','after','against','along','among','around','at','before','behind','below','beneath','beside','between','beyond','by','concerning','despite','down','during','except','for','from','in','inside','into','like','near','of','off','on','onto','out','outside','over','past','since','through','throughout','till','to','toward','under','underneath','until','up','upon','with','within','without',
        'i','me','my','mine','myself','you','your','yours','yourself','yourselves','he','him','his','himself','she','her','hers','herself','it','its','itself','we','us','our','ours','ourselves','they','them','their','theirs','themselves','this','that','these','those',
        'and','or','but','nor','yet','so','for',
        'the','a','an','some','any','each','every','either','neither','all','both','few','many','several',
        'is','am','are','was','were','be','being','been','do','does','did','doing','has','have','had','having','will','shall','should','can','could','may','might','must','ought','would',
        'not','no','only','own','same','such','than','too','very'
    ])


lemmatizer = WordNetLemmatizer()
CUSTOM_STOP_WORDS = build_custom_stop_words()


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in CUSTOM_STOP_WORDS]
    pos_tags = nltk.pos_tag(tokens)
    lemmatized_tokens = [lemmatizer.lemmatize(w, get_wordnet_pos(t)) for w, t in pos_tags]
    return ' '.join(lemmatized_tokens)
